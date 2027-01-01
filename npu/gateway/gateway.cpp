// Original C++17 NPU Hybrid Gateway component — MIT License.
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "http_client.hpp"
#include "mini_json.hpp"
#include "pruner.hpp"

namespace {

using qwen4::npu::ImmutablePruneCache;
using qwen4::npu::PruneConfig;
using qwen4::npu::PruneResult;
using qwen4::npu::RouteDecision;
namespace http = qwen4::npu::http;
namespace json = qwen4::npu::json;

struct GatewayConfig {
    std::string listen_host = "127.0.0.1";
    int listen_port = 8081;
    bool allow_non_loopback = false;

    std::string llm_host = "127.0.0.1";
    int llm_port = 8080;
    int llm_timeout_ms = 1800000;

    std::string npu_host = "127.0.0.1";
    int npu_port = 52625;
    int npu_timeout_ms = 10000;
    std::string npu_path = "/v1/systemone";

    bool default_prune = true;
    bool default_route = false;
    PruneConfig prune;

    size_t cache_max_entries = 4096;
    size_t cache_max_mb = 128;
};

struct Stats {
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> chat_requests{0};
    std::atomic<uint64_t> prune_requests{0};
    std::atomic<uint64_t> tool_msgs_seen{0};
    std::atomic<uint64_t> tool_msgs_pruned{0};
    std::atomic<uint64_t> tool_msgs_bypassed_short{0};
    std::atomic<uint64_t> tool_msgs_already_marked{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> route_calls{0};
    std::atomic<uint64_t> raw_chars_total{0};
    std::atomic<uint64_t> pruned_chars_total{0};
    std::atomic<uint64_t> npu_us_total{0};
    std::atomic<uint32_t> active_conns{0};
};

constexpr uint32_t kMaxConcurrentConns = 64;

struct IncomingRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;

    std::string get_header(std::string_view name) const {
        const std::string want = http::to_lower(name);
        for (const auto& kv : headers) {
            if (http::to_lower(kv.first) == want) return kv.second;
        }
        return {};
    }
};

struct GatewayState {
    GatewayConfig cfg;
    Stats stats;
    ImmutablePruneCache cache;

    explicit GatewayState(const GatewayConfig& c)
        : cfg(c), cache(c.cache_max_entries, c.cache_max_mb * 1024u * 1024u) {}
};

std::atomic<bool> g_stop{false};

void handle_signal(int) { g_stop.store(true); }

bool is_loopback_host(const std::string& host) {
    return host == "127.0.0.1" || host == "::1" || host == "localhost";
}

bool read_incoming_request(int fd, IncomingRequest& req, std::string& err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    std::string buf;
    if (!http::read_until(fd, buf, "\r\n\r\n", 128u * 1024u, deadline, err)) return false;

    const size_t hdr_end = buf.find("\r\n\r\n");
    const std::string hdr_block = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    const size_t line_end = hdr_block.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        if (!(iss >> req.method >> req.target >> req.version)) {
            err = "malformed request line";
            return false;
        }
        const size_t qm = req.target.find('?');
        req.path = (qm == std::string::npos) ? req.target : req.target.substr(0, qm);
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        const size_t next = hdr_block.find("\r\n", pos);
        const std::string line = hdr_block.substr(pos, (next == std::string::npos) ? std::string::npos : next - pos);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            req.headers.emplace_back(http::trim(line.substr(0, colon)), http::trim(line.substr(colon + 1)));
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    constexpr size_t kMaxReqBody = 32u * 1024u * 1024u;
    const std::string te = http::to_lower(req.get_header("transfer-encoding"));
    const std::string cl = req.get_header("content-length");
    if (te.find("chunked") != std::string::npos) {
        if (!http::read_chunked_body(fd, buf, req.body, kMaxReqBody, deadline, err)) return false;
    } else if (!cl.empty()) {
        const size_t content_len = static_cast<size_t>(std::strtoull(cl.c_str(), nullptr, 10));
        if (content_len > kMaxReqBody) {
            err = "request body too large";
            return false;
        }
        if (!http::read_exact(fd, buf, content_len, deadline, err)) return false;
        req.body = std::move(buf);
    }
    return true;
}

void send_simple_response(int fd, int status, const char* reason,
                          const std::string& content_type,
                          const std::string& body,
                          const std::vector<std::pair<std::string, std::string>>& extra_headers = {}) {
    std::string resp;
    resp.reserve(body.size() + 512);
    resp += "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    resp += "Content-Type: " + content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    for (const auto& kv : extra_headers) {
        resp += kv.first + ": " + kv.second + "\r\n";
    }
    resp += "Connection: close\r\n\r\n";
    resp += body;

    std::string err;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    (void)http::write_all(fd, resp.data(), resp.size(), deadline, err);
}

std::string extract_last_user_query(const json::Value& messages) {
    if (!messages.is_array()) return {};
    for (size_t i = messages.arr_val.size(); i-- > 0;) {
        const auto& m = messages.arr_val[i];
        if (!m.is_object()) continue;
        if (m.get_string_or("role") != "user") continue;
        const auto* c = m.get("content");
        if (!c) continue;
        if (c->is_string()) return c->str_val;
        if (c->is_array()) {
            std::string joined;
            for (const auto& part : c->arr_val) {
                if (part.is_object() && part.get_string_or("type") == "text") {
                    joined += part.get_string_or("text");
                    joined.push_back('\n');
                }
            }
            return joined;
        }
    }
    return {};
}

PruneResult prune_plain_text_once(GatewayState& st,
                                  std::string_view raw,
                                  std::string_view user_query,
                                  const PruneConfig& pcfg,
                                  bool piggyback_router) {
    PruneResult res;
    res.raw_chars = raw.size();
    res.pruned_chars = raw.size();
    res.text.assign(raw);

    // Split into line-aligned spans, capping uncertain blocks to <=14 if piggybacking router heads
    // so total questions in POST /v1/systemone stays <=16 (ONE single NPU forward pass!).
    PruneConfig eff = pcfg;
    if (piggyback_router && eff.max_uncertain_spans > 14) {
        eff.max_uncertain_spans = 14;
    }
    const auto spans = qwen4::npu::split_into_spans(raw, eff);
    res.span_count = spans.size();

    std::vector<size_t> uncertain;
    for (const auto& sp : spans) {
        if (!sp.force_keep) uncertain.push_back(sp.index);
    }
    res.uncertain_count = uncertain.size();

    // If every span is force-kept and we aren't piggybacking router heads, skip NPU!
    if (uncertain.empty() && !piggyback_router) {
        res.kept_count = spans.size();
        res.bypassed = true;
        res.span_scores.reserve(spans.size());
        for (const auto& sp : spans) {
            res.span_scores.push_back(qwen4::npu::SpanScore{
                sp.index, sp.start_line, sp.end_line, sp.force_keep, sp.force_reason, 1.0, true});
        }
        return res;
    }

    std::vector<std::string> qnames;
    const std::string payload = qwen4::npu::build_systemone_payload(
        spans, uncertain, user_query, eff, piggyback_router, qnames);

    const auto t0 = std::chrono::steady_clock::now();
    const http::Response npu_resp = http::post_json(
        st.cfg.npu_host, st.cfg.npu_port, st.cfg.npu_path, payload, st.cfg.npu_timeout_ms);
    const auto t1 = std::chrono::steady_clock::now();
    res.npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.stats.npu_us_total.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()));

    if (!npu_resp.ok() || npu_resp.status != 200) {
        res.fallback = true;
        res.error = !npu_resp.error.empty()
                        ? npu_resp.error
                        : ("FLM HTTP " + std::to_string(npu_resp.status));
        res.kept_count = spans.size();
        st.stats.fallbacks.fetch_add(1);
        return res;
    }

    json::Value parsed;
    std::string perr;
    if (!json::parse(npu_resp.body, parsed, perr) || !parsed.is_object()) {
        res.fallback = true;
        res.error = "invalid FLM JSON: " + perr;
        res.kept_count = spans.size();
        st.stats.fallbacks.fetch_add(1);
        return res;
    }

    const json::Value* answers = parsed.get("answers");
    if (!answers || !answers->is_object()) {
        res.fallback = true;
        res.error = "FLM JSON missing answers";
        res.kept_count = spans.size();
        st.stats.fallbacks.fetch_add(1);
        return res;
    }

    if (piggyback_router) {
        qwen4::npu::parse_router_answers(*answers, res.route);
        if (res.route.ran) st.stats.route_calls.fetch_add(1);
    }

    std::vector<bool> keep(spans.size(), true);
    res.span_scores.reserve(spans.size());
    std::unordered_map<size_t, double> uncertain_prob;
    for (size_t i = 0; i < uncertain.size(); ++i) {
        const json::Value* ans = answers->get(qnames[i]);
        if (!ans || !ans->is_object()) {
            keep[uncertain[i]] = true; // fail-safe: keep missing answer
            uncertain_prob[uncertain[i]] = 1.0;
            continue;
        }
        const double p_keep = ans->get_number_or("noul", 1.0);
        keep[uncertain[i]] = (p_keep >= eff.threshold);
        uncertain_prob[uncertain[i]] = p_keep;
    }
    (void)qwen4::npu::apply_contrast_relative_peak(
        uncertain, uncertain_prob, eff.rel_peak_topk, eff.rel_peak_ratio, keep);
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& sp = spans[i];
        const double sc = sp.force_keep ? 1.0 : uncertain_prob[sp.index];
        res.span_scores.push_back(qwen4::npu::SpanScore{
            sp.index, sp.start_line, sp.end_line, sp.force_keep, sp.force_reason, sc, keep[i]});
    }

    std::string candidate = qwen4::npu::reconstruct_pruned_text(spans, keep, res.kept_count);
    // Only replace if pruning actually saved bytes (never inflate short tool output!).
    if (candidate.size() < raw.size()) {
        res.text = std::move(candidate);
        res.pruned_chars = res.text.size();
    } else {
        res.kept_count = spans.size();
    }
    return res;
}

PruneResult prune_tool_text(GatewayState& st,
                            std::string_view session_id,
                            std::string_view tool_call_id,
                            std::string_view raw,
                            std::string_view user_query,
                            const PruneConfig& pcfg,
                            bool piggyback_router,
                            bool no_cache = false) {
    PruneResult res;
    res.raw_chars = raw.size();
    res.pruned_chars = raw.size();
    res.text.assign(raw);

    // Prevent double-pruning already pruned strings.
    if (raw.find(qwen4::npu::kPrunedMarkerPrefix) != std::string_view::npos &&
        raw.find(qwen4::npu::kPrunedMarkerSuffix) != std::string_view::npos) {
        res.bypassed = true;
        st.stats.tool_msgs_already_marked.fetch_add(1);
        return res;
    }

    // Short-output bypass (0 ms NPU overhead).
    if (raw.size() < pcfg.min_prune_chars) {
        res.bypassed = true;
        st.stats.tool_msgs_bypassed_short.fetch_add(1);
        return res;
    }

    // Immutable KV-safe cache lookup keyed by (session_id, tool_call_id, sha256(raw)).
    const std::string cache_key = ImmutablePruneCache::make_key(session_id, tool_call_id, raw);
    if (!no_cache) {
        ImmutablePruneCache::Entry cached;
        if (st.cache.get(cache_key, cached)) {
            res.text = std::move(cached.text);
            res.pruned_chars = res.text.size();
            res.span_count = cached.span_count;
            res.kept_count = cached.kept_count;
            res.cache_hit = true;
            res.fallback = cached.was_fallback;
            st.stats.cache_hits.fetch_add(1);
            return res;
        }
    }

    // Handle JSON-enveloped tool outputs (e.g. JSON-enveloped read_file {"content":"...\n..."},
    // terminal {"output":"...\n...","exit_code":0}, web_extract {"results":[{"content":"...\n..."}]})
    // by pruning unescaped multiline payload fields while preserving valid outer JSON & metadata.
    if (qwen4::npu::starts_with_json_object(raw)) {
        json::Value env;
        std::string jerr;
        if (json::parse(raw, env, jerr) && env.is_object()) {
            auto targets = qwen4::npu::extract_json_envelope_targets(env, pcfg.min_prune_chars, 4);
            if (!targets.empty()) {
                bool any_changed = false;
                bool all_bypassed = true;
                for (size_t ti = 0; ti < targets.size(); ++ti) {
                    std::string* field = targets[ti];
                    PruneResult sub = prune_plain_text_once(
                        st, *field, user_query, pcfg, piggyback_router && (ti == 0));
                    res.span_count += sub.span_count;
                    res.uncertain_count += sub.uncertain_count;
                    res.kept_count += sub.kept_count;
                    res.npu_ms += sub.npu_ms;
                    if (!sub.bypassed) all_bypassed = false;
                    if (sub.fallback) {
                        res.fallback = true;
                        if (res.error.empty()) res.error = sub.error;
                    }
                    if (sub.route.ran && !res.route.ran) res.route = sub.route;
                    if (targets.size() == 1) res.span_scores = std::move(sub.span_scores);
                    if (sub.pruned_chars < field->size()) {
                        *field = std::move(sub.text);
                        any_changed = true;
                    }
                }
                res.bypassed = all_bypassed;
                if (any_changed) {
                    std::string candidate = json::dump(env);
                    if (candidate.size() < raw.size()) {
                        res.text = std::move(candidate);
                        res.pruned_chars = res.text.size();
                        st.stats.tool_msgs_pruned.fetch_add(1);
                    }
                }
                // Pin final outer JSON in immutable cache so Turn t+1 stays 100% byte-identical!
                if (!no_cache) st.cache.put(cache_key, {res.text, res.span_count, res.kept_count, res.fallback});
                return res;
            }
        }
    }

    res = prune_plain_text_once(st, raw, user_query, pcfg, piggyback_router);
    if (res.pruned_chars < raw.size()) {
        st.stats.tool_msgs_pruned.fetch_add(1);
    }
    // Pin result (including raw fallback) in immutable cache so Turn t+1 stays 100% byte-identical!
    if (!no_cache) st.cache.put(cache_key, {res.text, res.span_count, res.kept_count, res.fallback});
    return res;
}

RouteDecision run_router_only(GatewayState& st, std::string_view user_query, double& out_ms, bool& out_fallback) {
    RouteDecision rd;
    out_ms = 0.0;
    out_fallback = false;
    if (user_query.empty()) return rd;

    const std::string payload = qwen4::npu::build_router_only_payload(user_query, st.cfg.prune.model_tag);
    const auto t0 = std::chrono::steady_clock::now();
    const http::Response resp = http::post_json(
        st.cfg.npu_host, st.cfg.npu_port, st.cfg.npu_path, payload, st.cfg.npu_timeout_ms);
    const auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.stats.npu_us_total.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()));

    if (!resp.ok() || resp.status != 200) {
        out_fallback = true;
        st.stats.fallbacks.fetch_add(1);
        return rd;
    }
    json::Value parsed;
    std::string err;
    if (!json::parse(resp.body, parsed, err) || !parsed.is_object()) {
        out_fallback = true;
        st.stats.fallbacks.fetch_add(1);
        return rd;
    }
    if (const json::Value* answers = parsed.get("answers"); answers && answers->is_object()) {
        qwen4::npu::parse_router_answers(*answers, rd);
        if (rd.ran) st.stats.route_calls.fetch_add(1);
    }
    return rd;
}

void proxy_to_llm(GatewayState& st,
                  int client_fd,
                  const IncomingRequest& req,
                  const std::string& forward_body,
                  const std::vector<std::pair<std::string, std::string>>& debug_headers) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(st.cfg.llm_timeout_ms);
    std::string err;
    const int up_fd = http::connect_with_timeout(st.cfg.llm_host, st.cfg.llm_port, deadline, err);
    if (up_fd < 0) {
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"upstream llama-server unavailable: " + err + "\"}}",
                             debug_headers);
        return;
    }

    std::string up_req;
    up_req.reserve(forward_body.size() + 512);
    up_req += req.method + " " + req.target + " HTTP/1.1\r\n";
    up_req += "Host: " + st.cfg.llm_host + ":" + std::to_string(st.cfg.llm_port) + "\r\n";
    for (const auto& kv : req.headers) {
        const std::string lk = http::to_lower(kv.first);
        if (lk == "host" || lk == "content-length" || lk == "transfer-encoding" ||
            lk == "connection" || lk == "keep-alive") {
            continue;
        }
        up_req += kv.first + ": " + kv.second + "\r\n";
    }
    if (!forward_body.empty()) {
        up_req += "Content-Length: " + std::to_string(forward_body.size()) + "\r\n";
    }
    up_req += "Connection: close\r\n\r\n";
    up_req += forward_body;

    if (!http::write_all(up_fd, up_req.data(), up_req.size(), deadline, err)) {
        ::close(up_fd);
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"failed sending to llama-server\"}}",
                             debug_headers);
        return;
    }

    // Read response headers, inject debug headers cleanly, then stream body unbuffered (SSE-safe!).
    std::string buf;
    if (!http::read_until(up_fd, buf, "\r\n\r\n", 128u * 1024u, deadline, err)) {
        ::close(up_fd);
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"failed reading llama-server headers\"}}",
                             debug_headers);
        return;
    }
    const size_t hdr_end = buf.find("\r\n\r\n");
    const std::string raw_hdr = buf.substr(0, hdr_end);
    // Normalize response Connection header to close so keep-alive HTTP clients (httpx/OpenAI SDK)
    // never attempt to reuse this one-request-per-connection socket on the next turn.
    std::string out_hdr;
    out_hdr.reserve(raw_hdr.size() + 256);
    {
        size_t pos = 0;
        bool first = true;
        while (pos <= raw_hdr.size()) {
            const size_t next = raw_hdr.find("\r\n", pos);
            const std::string line = raw_hdr.substr(pos, (next == std::string::npos) ? std::string::npos : next - pos);
            bool drop = false;
            if (!first) {
                const size_t colon = line.find(':');
                if (colon != std::string::npos) {
                    const std::string lk = http::to_lower(http::trim(line.substr(0, colon)));
                    if (lk == "connection" || lk == "keep-alive") drop = true;
                }
            }
            if (!drop) {
                if (!first) out_hdr += "\r\n";
                out_hdr += line;
            }
            first = false;
            if (next == std::string::npos) break;
            pos = next + 2;
        }
    }
    out_hdr += "\r\nConnection: close";
    for (const auto& kv : debug_headers) {
        out_hdr += "\r\n" + kv.first + ": " + kv.second;
    }
    out_hdr += "\r\n\r\n";
    buf.erase(0, hdr_end + 4);

    if (!http::write_all(client_fd, out_hdr.data(), out_hdr.size(), deadline, err)) {
        ::close(up_fd);
        return;
    }
    if (!buf.empty() && !http::write_all(client_fd, buf.data(), buf.size(), deadline, err)) {
        ::close(up_fd);
        return;
    }

    char tmp[8192];
    while (true) {
        const ssize_t n = http::read_some(up_fd, tmp, sizeof(tmp), deadline, err);
        if (n <= 0) break;
        if (!http::write_all(client_fd, tmp, static_cast<size_t>(n), deadline, err)) break;
    }
    ::close(up_fd);
}

void handle_stats(GatewayState& st, int fd) {
    json::Value v = json::Value::make_object();
    v.set("requests", json::Value::make_int(static_cast<int64_t>(st.stats.requests.load())));
    v.set("chat_requests", json::Value::make_int(static_cast<int64_t>(st.stats.chat_requests.load())));
    v.set("prune_requests", json::Value::make_int(static_cast<int64_t>(st.stats.prune_requests.load())));
    v.set("tool_msgs_seen", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_seen.load())));
    v.set("tool_msgs_pruned", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_pruned.load())));
    v.set("tool_msgs_bypassed_short", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_bypassed_short.load())));
    v.set("tool_msgs_already_marked", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_already_marked.load())));
    v.set("cache_hits", json::Value::make_int(static_cast<int64_t>(st.stats.cache_hits.load())));
    v.set("cache_entries", json::Value::make_int(static_cast<int64_t>(st.cache.size())));
    v.set("fallbacks", json::Value::make_int(static_cast<int64_t>(st.stats.fallbacks.load())));
    v.set("route_calls", json::Value::make_int(static_cast<int64_t>(st.stats.route_calls.load())));
    v.set("raw_chars_total", json::Value::make_int(static_cast<int64_t>(st.stats.raw_chars_total.load())));
    v.set("pruned_chars_total", json::Value::make_int(static_cast<int64_t>(st.stats.pruned_chars_total.load())));
    v.set("npu_ms_total", json::Value::make_number(static_cast<double>(st.stats.npu_us_total.load()) / 1000.0));
    send_simple_response(fd, 200, "OK", "application/json", json::dump(v));
}

void handle_direct_prune(GatewayState& st, int fd, const IncomingRequest& req) {
    st.stats.prune_requests.fetch_add(1);
    json::Value body;
    std::string err;
    if (!json::parse(req.body, body, err) || !body.is_object()) {
        send_simple_response(fd, 400, "Bad Request", "application/json",
                             "{\"error\":\"invalid JSON body\"}");
        return;
    }
    const std::string raw = body.get_string_or("state");
    const std::string query = body.get_string_or("query");
    const std::string session_id = body.get_string_or("session_id", req.get_header("X-Session-Id"));
    const std::string tool_call_id = body.get_string_or("tool_call_id");
    const bool route = body.get_bool_or("route", false);

    PruneConfig pcfg = st.cfg.prune;
    if (const auto* t = body.get("threshold"); t && t->is_number()) pcfg.threshold = t->num_val;
    if (const auto* r = body.get("rubric"); r && r->is_string()) pcfg.rubric = r->str_val;
    if (const auto* fk = body.get("force_keep"); fk && fk->is_bool()) pcfg.force_keep = fk->bool_val;
    if (const auto* pk = body.get("rel_peak_topk"); pk && pk->is_number() && pk->num_val >= 0) {
        pcfg.rel_peak_topk = static_cast<size_t>(pk->num_val);
    }
    if (const auto* prr = body.get("rel_peak_ratio"); prr && prr->is_number() && prr->num_val > 0.0) {
        pcfg.rel_peak_ratio = prr->num_val;
    }
    if (const std::string hfk = req.get_header("X-NPU-Force-Keep"); !hfk.empty()) {
        pcfg.force_keep = (hfk != "0" && hfk != "false");
    }
    const bool no_cache = body.get_bool_or("no_cache", false);

    const PruneResult pr = prune_tool_text(st, session_id.empty() ? "default" : session_id,
                                           tool_call_id, raw, query, pcfg, route, no_cache);
    st.stats.raw_chars_total.fetch_add(pr.raw_chars);
    st.stats.pruned_chars_total.fetch_add(pr.pruned_chars);

    json::Value out = json::Value::make_object();
    out.set("pruned_text", json::Value::make_string(pr.text));
    out.set("raw_chars", json::Value::make_int(static_cast<int64_t>(pr.raw_chars)));
    out.set("pruned_chars", json::Value::make_int(static_cast<int64_t>(pr.pruned_chars)));
    out.set("span_count", json::Value::make_int(static_cast<int64_t>(pr.span_count)));
    out.set("uncertain_count", json::Value::make_int(static_cast<int64_t>(pr.uncertain_count)));
    out.set("kept_count", json::Value::make_int(static_cast<int64_t>(pr.kept_count)));
    out.set("bypassed", json::Value::make_bool(pr.bypassed));
    out.set("cache_hit", json::Value::make_bool(pr.cache_hit));
    out.set("fallback", json::Value::make_bool(pr.fallback));
    out.set("npu_ms", json::Value::make_number(pr.npu_ms));
    if (!pr.error.empty()) out.set("error", json::Value::make_string(pr.error));
    if (pr.route.ran) {
        json::Value rv = json::Value::make_object();
        rv.set("effort", json::Value::make_string(pr.route.effort));
        rv.set("domain", json::Value::make_string(pr.route.domain));
        rv.set("spec_n_max", json::Value::make_int(pr.route.spec_n_max));
        rv.set("reasoning_budget", json::Value::make_int(pr.route.reasoning_budget));
        rv.set("jp_guard", json::Value::make_bool(pr.route.jp_guard));
        out.set("route", std::move(rv));
    }
    if (!pr.span_scores.empty()) {
        json::Value ss = json::Value::make_array();
        for (const auto& s : pr.span_scores) {
            json::Value item = json::Value::make_object();
            item.set("index", json::Value::make_int(static_cast<int64_t>(s.index)));
            item.set("start_line", json::Value::make_int(static_cast<int64_t>(s.start_line)));
            item.set("end_line", json::Value::make_int(static_cast<int64_t>(s.end_line)));
            item.set("force_keep", json::Value::make_bool(s.force_keep));
            if (!s.force_reason.empty()) item.set("force_reason", json::Value::make_string(s.force_reason));
            item.set("noul", json::Value::make_number(s.noul));
            item.set("kept", json::Value::make_bool(s.kept));
            ss.arr_val.push_back(std::move(item));
        }
        out.set("span_scores", std::move(ss));
    }
    send_simple_response(fd, 200, "OK", "application/json", json::dump(out));
}

void handle_chat_completions(GatewayState& st, int fd, const IncomingRequest& req) {
    st.stats.chat_requests.fetch_add(1);

    // Per-request ABBA toggle headers.
    bool do_prune = st.cfg.default_prune;
    bool do_route = st.cfg.default_route;
    bool debug = false;
    PruneConfig pcfg = st.cfg.prune;

    if (const std::string h = req.get_header("X-NPU-Prune"); !h.empty()) do_prune = (h != "0" && h != "false");
    if (const std::string h = req.get_header("X-NPU-Route"); !h.empty()) do_route = (h != "0" && h != "false");
    if (const std::string h = req.get_header("X-NPU-Debug"); !h.empty()) debug = (h == "1" || h == "true");
    if (const std::string h = req.get_header("X-NPU-Rubric"); !h.empty()) pcfg.rubric = h;
    if (const std::string h = req.get_header("X-NPU-Force-Keep"); !h.empty()) pcfg.force_keep = (h != "0" && h != "false");
    if (const std::string h = req.get_header("X-NPU-Prune-Threshold"); !h.empty()) {
        pcfg.threshold = std::strtod(h.c_str(), nullptr);
    }
    std::string session_id = req.get_header("X-Session-Id");
    if (session_id.empty()) session_id = req.get_header("X-NPU-Session-Id");
    if (session_id.empty()) session_id = "default";

    std::vector<std::pair<std::string, std::string>> dbg;
    if (!do_prune && !do_route) {
        if (debug) {
            dbg.emplace_back("X-NPU-Prune-Active", "0");
            dbg.emplace_back("X-NPU-Route-Active", "0");
        }
        proxy_to_llm(st, fd, req, req.body, dbg);
        return;
    }

    json::Value body;
    std::string err;
    if (!json::parse(req.body, body, err) || !body.is_object()) {
        // Fail-open pass-through on non-standard JSON body.
        proxy_to_llm(st, fd, req, req.body, dbg);
        return;
    }

    const std::string user_query = extract_last_user_query(
        body.get("messages") ? *body.get("messages") : json::Value::make_null());

    bool modified = false;
    bool any_fallback = false;
    bool any_cache_hit = false;
    size_t raw_chars_sum = 0;
    size_t pruned_chars_sum = 0;
    size_t spans_sum = 0;
    size_t kept_sum = 0;
    double npu_ms_sum = 0.0;
    RouteDecision rd;

    if (do_prune) {
        if (json::Value* msgs = body.get_mut("messages"); msgs && msgs->is_array()) {
            // Find the last uncached/new tool message so we piggyback router heads at most once!
            ssize_t last_tool_idx = -1;
            for (size_t i = 0; i < msgs->arr_val.size(); ++i) {
                const auto& m = msgs->arr_val[i];
                if (m.is_object() && m.get_string_or("role") == "tool") {
                    last_tool_idx = static_cast<ssize_t>(i);
                }
            }
            for (size_t i = 0; i < msgs->arr_val.size(); ++i) {
                auto& m = msgs->arr_val[i];
                if (!m.is_object() || m.get_string_or("role") != "tool") continue;
                json::Value* content = m.get_mut("content");
                if (!content) continue;
                const std::string tcid = m.get_string_or("tool_call_id");
                const bool piggyback = do_route && !rd.ran && (static_cast<ssize_t>(i) == last_tool_idx);

                auto apply_to_str = [&](std::string& target, const std::string& key_id, bool do_pb) {
                    st.stats.tool_msgs_seen.fetch_add(1);
                    PruneResult pr = prune_tool_text(st, session_id, key_id, target, user_query, pcfg, do_pb);
                    raw_chars_sum += pr.raw_chars;
                    pruned_chars_sum += pr.pruned_chars;
                    spans_sum += pr.span_count;
                    kept_sum += pr.kept_count;
                    npu_ms_sum += pr.npu_ms;
                    if (pr.fallback) any_fallback = true;
                    if (pr.cache_hit) any_cache_hit = true;
                    if (pr.route.ran) rd = pr.route;
                    if (pr.text != target) {
                        target = std::move(pr.text);
                        modified = true;
                    }
                };

                if (content->is_string()) {
                    apply_to_str(content->str_val, tcid, piggyback);
                } else if (content->is_array()) {
                    for (size_t pi = 0; pi < content->arr_val.size(); ++pi) {
                        auto& part = content->arr_val[pi];
                        if (!part.is_object() || part.get_string_or("type") != "text") continue;
                        if (json::Value* txt = part.get_mut("text"); txt && txt->is_string()) {
                            apply_to_str(txt->str_val, tcid + "#" + std::to_string(pi), piggyback && (pi == 0));
                        }
                    }
                }
            }
        }
    }

    st.stats.raw_chars_total.fetch_add(raw_chars_sum);
    st.stats.pruned_chars_total.fetch_add(pruned_chars_sum);

    if (do_route && !rd.ran && !user_query.empty()) {
        double rms = 0.0;
        bool rfb = false;
        rd = run_router_only(st, user_query, rms, rfb);
        npu_ms_sum += rms;
        if (rfb) any_fallback = true;
    }

    if (rd.ran) {
        // Apply adaptive routing ONLY when caller did not explicitly pin the field.
        if (!body.get("speculative.n_max") && !body.get("speculative")) {
            body.set("speculative.n_max", json::Value::make_int(rd.spec_n_max));
            modified = true;
        }
        if (rd.reasoning_budget >= 0 && !body.get("reasoning_budget")) {
            body.set("reasoning_budget", json::Value::make_int(rd.reasoning_budget));
            modified = true;
        }
    }

    if (debug) {
        dbg.emplace_back("X-NPU-Ms", std::to_string(npu_ms_sum));
        dbg.emplace_back("X-NPU-Raw-Chars", std::to_string(raw_chars_sum));
        dbg.emplace_back("X-NPU-Pruned-Chars", std::to_string(pruned_chars_sum));
        dbg.emplace_back("X-NPU-Span-Count", std::to_string(spans_sum));
        dbg.emplace_back("X-NPU-Kept-Count", std::to_string(kept_sum));
        dbg.emplace_back("X-NPU-Cache-Hit", any_cache_hit ? "1" : "0");
        dbg.emplace_back("X-NPU-Fallback", any_fallback ? "1" : "0");
        if (rd.ran) {
            dbg.emplace_back("X-NPU-Route-Choice", rd.domain + ":" + rd.effort);
            dbg.emplace_back("X-NPU-Spec-NMax", std::to_string(rd.spec_n_max));
            dbg.emplace_back("X-NPU-JP-Guard-Hint", rd.jp_guard ? "1" : "0");
        }
    }

    const std::string forward_body = modified ? json::dump(body) : req.body;
    proxy_to_llm(st, fd, req, forward_body, dbg);
}

void handle_client(std::shared_ptr<GatewayState> st, int fd) {
    struct ClientGuard {
        std::shared_ptr<GatewayState> st;
        int fd;
        ~ClientGuard() {
            if (fd >= 0) ::close(fd);
            st->stats.active_conns.fetch_sub(1);
        }
    } guard{st, fd};

    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    IncomingRequest req;
    std::string err;
    if (!read_incoming_request(fd, req, err)) {
        send_simple_response(fd, 400, "Bad Request", "application/json",
                             "{\"error\":\"" + err + "\"}");
        return;
    }

    st->stats.requests.fetch_add(1);

    if (req.method == "GET" && req.path == "/gateway/health") {
        send_simple_response(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
        return;
    }
    if (req.method == "GET" && req.path == "/gateway/stats") {
        handle_stats(*st, fd);
        return;
    }
    if (req.method == "POST" && req.path == "/gateway/prune") {
        handle_direct_prune(*st, fd, req);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(*st, fd, req);
        return;
    }
    proxy_to_llm(*st, fd, req, req.body, {});
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --listen-host HOST         Default: 127.0.0.1\n"
              << "  --listen-port PORT         Default: 8081\n"
              << "  --allow-non-loopback       Allow binding non-loopback address\n"
              << "  --llm-host HOST            Default: 127.0.0.1\n"
              << "  --llm-port PORT            Default: 8080\n"
              << "  --llm-timeout-ms MS        Default: 1800000\n"
              << "  --npu-host HOST            Default: 127.0.0.1\n"
              << "  --npu-port PORT            Default: 52625\n"
              << "  --npu-timeout-ms MS        Default: 10000\n"
              << "  --model TAG                Optional model field for /v1/systemone\n"
              << "  --min-prune-chars N        Default: 600\n"
              << "  --max-npu-chars N          Default: 64000\n"
              << "  --prune-threshold F        Default: 0.20\n"
              << "  --force-keep 0|1           Default: 1 (0 = pure NPU-only ablation)\n"
              << "  --rel-peak-topk K          Contrast-gated top-K rescue (default: 0 = OFF)\n"
              << "  --rel-peak-ratio R         Min ratio vs median uncertain p (default: 1.8)\n"
              << "  --rubric en|jp             Default: en\n"
              << "  --enable-prune 0|1         Default: 1\n"
              << "  --enable-route 0|1         Default: 0\n";
}

} // namespace

int main(int argc, char** argv) {
    GatewayConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--listen-host") cfg.listen_host = need("--listen-host");
        else if (arg == "--listen-port") cfg.listen_port = std::atoi(need("--listen-port").c_str());
        else if (arg == "--allow-non-loopback") cfg.allow_non_loopback = true;
        else if (arg == "--llm-host") cfg.llm_host = need("--llm-host");
        else if (arg == "--llm-port") cfg.llm_port = std::atoi(need("--llm-port").c_str());
        else if (arg == "--llm-timeout-ms") cfg.llm_timeout_ms = std::atoi(need("--llm-timeout-ms").c_str());
        else if (arg == "--npu-host") cfg.npu_host = need("--npu-host");
        else if (arg == "--npu-port") cfg.npu_port = std::atoi(need("--npu-port").c_str());
        else if (arg == "--npu-timeout-ms") cfg.npu_timeout_ms = std::atoi(need("--npu-timeout-ms").c_str());
        else if (arg == "--model") cfg.prune.model_tag = need("--model");
        else if (arg == "--min-prune-chars") cfg.prune.min_prune_chars = static_cast<size_t>(std::strtoull(need("--min-prune-chars").c_str(), nullptr, 10));
        else if (arg == "--max-npu-chars") cfg.prune.max_npu_chars = static_cast<size_t>(std::strtoull(need("--max-npu-chars").c_str(), nullptr, 10));
        else if (arg == "--prune-threshold") cfg.prune.threshold = std::strtod(need("--prune-threshold").c_str(), nullptr);
        else if (arg == "--force-keep") cfg.prune.force_keep = (need("--force-keep") != "0");
        else if (arg == "--rel-peak-topk") cfg.prune.rel_peak_topk = static_cast<size_t>(std::strtoull(need("--rel-peak-topk").c_str(), nullptr, 10));
        else if (arg == "--rel-peak-ratio") cfg.prune.rel_peak_ratio = std::strtod(need("--rel-peak-ratio").c_str(), nullptr);
        else if (arg == "--rubric") cfg.prune.rubric = need("--rubric");
        else if (arg == "--enable-prune") cfg.default_prune = (need("--enable-prune") != "0");
        else if (arg == "--enable-route") cfg.default_route = (need("--enable-route") != "0");
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown arg: " << arg << "\n"; print_usage(argv[0]); return 2; }
    }

    if (!cfg.allow_non_loopback && !is_loopback_host(cfg.listen_host)) {
        std::cerr << "Refusing non-loopback bind (" << cfg.listen_host
                  << ") without --allow-non-loopback\n";
        return 2;
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    const int listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd < 0) {
        std::cerr << "socket(): " << std::strerror(errno) << "\n";
        return 1;
    }
    int one = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.listen_port));
    const std::string bind_ip = (cfg.listen_host == "localhost") ? "127.0.0.1" : cfg.listen_host;
    if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "Invalid IPv4 listen host: " << cfg.listen_host << "\n";
        ::close(listen_fd);
        return 2;
    }
    if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "bind(" << bind_ip << ":" << cfg.listen_port << "): " << std::strerror(errno) << "\n";
        ::close(listen_fd);
        return 1;
    }
    if (::listen(listen_fd, 64) < 0) {
        std::cerr << "listen(): " << std::strerror(errno) << "\n";
        ::close(listen_fd);
        return 1;
    }

    auto state = std::make_shared<GatewayState>(cfg);
    std::cout << "npu_hybrid_gateway listening on " << bind_ip << ":" << cfg.listen_port
              << " -> llm=" << cfg.llm_host << ":" << cfg.llm_port
              << " npu=" << cfg.npu_host << ":" << cfg.npu_port << cfg.npu_path
              << " prune=" << (cfg.default_prune ? 1 : 0)
              << " route=" << (cfg.default_route ? 1 : 0)
              << " thresh=" << cfg.prune.threshold
              << " rubric=" << cfg.prune.rubric << std::endl;

    while (!g_stop.load()) {
        struct pollfd pfd{};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, 250);
        if (prc <= 0) continue;
        struct sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        const int cli_fd = ::accept4(listen_fd, reinterpret_cast<struct sockaddr*>(&cli), &clen, SOCK_CLOEXEC);
        if (cli_fd < 0) continue;
        const uint32_t cur = state->stats.active_conns.fetch_add(1);
        if (cur >= kMaxConcurrentConns) {
            state->stats.active_conns.fetch_sub(1);
            send_simple_response(cli_fd, 503, "Service Unavailable", "application/json",
                                 "{\"error\":\"gateway max concurrent connections reached\"}");
            ::close(cli_fd);
            continue;
        }
        std::thread(handle_client, state, cli_fd).detach();
    }

    ::close(listen_fd);
    return 0;
}
