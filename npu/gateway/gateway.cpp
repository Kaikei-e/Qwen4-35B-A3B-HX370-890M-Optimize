// Original C++17 NPU Hybrid Gateway component — MIT License.
// OpenAI-compatible proxy in front of llama-server. Shortens long tool outputs before prefill and
// can watch the reasoning stream with an NPU decision model. See docs/npu-hybrid.md.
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
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>

#include "line_diff.hpp"
#include "http_client.hpp"
#include "mini_json.hpp"
#include "pruner.hpp"
#include "sha256.hpp"
#include "state_store.hpp"
#include "text_utils.hpp"
#include "reasoning_watch.hpp"

namespace {

namespace http = qwen4::npu::http;
namespace json = qwen4::npu::json;
using namespace qwen4::gw;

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

    std::string state_dir = default_state_dir();
    int retention_days = 14;
    std::string thresholds_file;

    Arm default_arm = Arm::B;
    StageFlags default_stages;
    bool default_telemetry = false; // T0 log: tool arguments and reasoning excerpts, so opt-in
    bool default_route = false;

    PruneConfig prune;
    WatchConfig watch;

    size_t cache_max_entries = 4096;
    size_t cache_max_mb = 128;
};

struct Stats {
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> chat_requests{0};
    std::atomic<uint64_t> prune_requests{0};
    std::atomic<uint64_t> tool_msgs_seen{0};
    std::atomic<uint64_t> tool_msgs_pruned{0};
    std::atomic<uint64_t> tool_msgs_diffed{0};
    std::atomic<uint64_t> tool_msgs_bypassed{0};
    std::atomic<uint64_t> tool_msgs_circuit_broken{0};
    std::atomic<uint64_t> rereads_detected{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> npu_calls{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> route_calls{0};
    std::atomic<uint64_t> watch_requests{0};
    std::atomic<uint64_t> watch_triggers{0};
    std::atomic<uint64_t> watch_controls_sent{0};
    std::atomic<uint64_t> raw_chars_total{0};
    std::atomic<uint64_t> out_chars_total{0};
    std::atomic<uint64_t> npu_us_total{0};
    std::atomic<uint32_t> active_conns{0};
};

constexpr uint32_t kMaxConcurrentConns = 64;
constexpr size_t kMaxJsonFields = 8; // long text fields shortened per JSON tool output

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

// Conversation ID supplied by the client. Without one, all clients share the "default" session.
std::string session_id_of(const IncomingRequest& req) {
    std::string id = req.get_header("X-Session-Id");
    if (id.empty()) id = req.get_header("X-NPU-Session-Id");
    return id.empty() ? "default" : id;
}

struct GatewayState {
    GatewayConfig cfg;
    Stats stats;
    StateStore store;
    ThresholdTable thresholds;

    explicit GatewayState(const GatewayConfig& c)
        : cfg(c),
          store(c.state_dir, c.retention_days, c.cache_max_entries, c.cache_max_mb * 1024u * 1024u) {}
};

std::atomic<bool> g_stop{false};

void handle_signal(int) { g_stop.store(true); }

bool is_loopback_host(const std::string& host) {
    return host == "127.0.0.1" || host == "::1" || host == "localhost";
}

bool parse_bool_header(std::string_view v, bool fallback) {
    if (v.empty()) return fallback;
    const std::string l = http::to_lower(http::trim(v));
    if (l == "0" || l == "false" || l == "off" || l == "no") return false;
    if (l == "1" || l == "true" || l == "on" || l == "yes") return true;
    return fallback;
}

Arm parse_arm_header(std::string_view v, Arm fallback) {
    if (v.empty()) return fallback;
    const std::string l = http::to_lower(http::trim(v));
    if (l == "a" || l == "passthrough" || l == "none") return Arm::A;
    if (l == "b" || l == "rules" || l == "rule") return Arm::B;
    if (l == "c" || l == "v31") return Arm::C;
    if (l == "d" || l == "v32") return Arm::D;
    return fallback;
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

std::string message_content_to_string(const json::Value* content) {
    if (!content) return {};
    if (content->is_string()) return content->str_val;
    if (content->is_array()) {
        std::string joined;
        for (const auto& part : content->arr_val) {
            if (part.is_object() && part.get_string_or("type") == "text") {
                joined += part.get_string_or("text");
                joined.push_back('\n');
            }
        }
        return joined;
    }
    return {};
}

std::string extract_last_user_query(const json::Value& messages) {
    if (!messages.is_array()) return {};
    for (size_t i = messages.arr_val.size(); i-- > 0;) {
        const auto& m = messages.arr_val[i];
        if (!m.is_object() || m.get_string_or("role") != "user") continue;
        return message_content_to_string(m.get("content"));
    }
    return {};
}

struct ToolCallMeta {
    std::string tool_name;
    std::string tool_args;
    std::string norm_target;
};

struct HistoryContext {
    std::unordered_map<std::string, ToolCallMeta> call_meta_by_id;
    std::unordered_map<std::string, std::string> present_tool_msgs;
    // Per message index: preceding assistant thinking tail (200 codepoints)
    std::vector<std::string> prev_thinking_at;
    // Per message index: consecutive identical target streak ending at index (inclusive)
    std::vector<size_t> consecutive_streak_at;
};

HistoryContext analyze_history(const json::Value& messages) {
    HistoryContext ctx;
    if (!messages.is_array()) return ctx;
    const size_t n = messages.arr_val.size();
    ctx.prev_thinking_at.resize(n);
    ctx.consecutive_streak_at.assign(n, 0);

    std::string latest_thinking;
    std::string last_tool_target;
    size_t streak = 0;

    for (size_t i = 0; i < n; ++i) {
        const auto& m = messages.arr_val[i];
        if (!m.is_object()) continue;
        const std::string role = m.get_string_or("role");
        if (role == "assistant") {
            std::string rc = m.get_string_or("reasoning_content");
            if (rc.empty()) rc = m.get_string_or("thinking");
            if (rc.empty()) {
                const std::string ctext = message_content_to_string(m.get("content"));
                rc = extract_think_tag_content(ctext);
            }
            if (!rc.empty()) {
                latest_thinking = utf8_suffix_codepoints(rc, 200);
            }
            if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc : tcs->arr_val) {
                    if (!tc.is_object()) continue;
                    const std::string cid = tc.get_string_or("id");
                    if (cid.empty()) continue;
                    ToolCallMeta meta;
                    if (const auto* fn = tc.get("function"); fn && fn->is_object()) {
                        meta.tool_name = fn->get_string_or("name");
                        if (const auto* av = fn->get("arguments")) {
                            meta.tool_args = av->is_string() ? av->str_val : json::dump(*av);
                        }
                    } else {
                        meta.tool_name = tc.get_string_or("name");
                        if (const auto* av = tc.get("arguments")) {
                            meta.tool_args = av->is_string() ? av->str_val : json::dump(*av);
                        }
                    }
                    meta.norm_target = normalize_tool_target(meta.tool_name, meta.tool_args);
                    ctx.call_meta_by_id[cid] = std::move(meta);
                }
            }
        } else if (role == "tool") {
            ctx.prev_thinking_at[i] = latest_thinking;
            const std::string cid = m.get_string_or("tool_call_id");
            const std::string content = message_content_to_string(m.get("content"));
            if (!cid.empty()) {
                ctx.present_tool_msgs[cid] = content;
            }
            auto it = ctx.call_meta_by_id.find(cid);
            std::string cur_target = (it != ctx.call_meta_by_id.end()) ? it->second.norm_target : std::string{};
            if (!cur_target.empty() && cur_target == last_tool_target) {
                ++streak;
            } else {
                last_tool_target = cur_target;
                streak = cur_target.empty() ? 0 : 1;
            }
            ctx.consecutive_streak_at[i] = streak;
        }
    }
    return ctx;
}

struct EffectivePolicy {
    Arm arm = Arm::A;
    StageFlags stages;
    bool enable_t0 = true;
    bool enable_t1 = false;
    bool enable_t2 = false;
    bool enable_t3 = false;
    bool enable_t4 = false;
    bool rules_only = false;       // Arm B: NEVER call NPU
    bool v31_compat = false;       // Arm C: v31 marker, user_query, kJaFatal, th=0.15, rel_peak=2/1.65
    bool allow_body_mutation = false;
    bool do_route = false;
    PruneConfig prune;
    WatchConfig watch;

    std::string mode_label() const {
        if (arm == Arm::D) return "D:" + stages.to_string();
        return arm_name(arm);
    }
};

EffectivePolicy resolve_policy(const GatewayConfig& cfg, const IncomingRequest& req) {
    EffectivePolicy p;
    p.prune = cfg.prune;
    p.watch = cfg.watch;
    p.enable_t0 = cfg.default_telemetry;
    p.do_route = cfg.default_route;

    // X-NPU-Arm wins. X-NPU-Prune: 0 is the simple per-request bypass.
    p.arm = parse_arm_header(req.get_header("X-NPU-Arm"), cfg.default_arm);
    if (req.get_header("X-NPU-Arm").empty() && !parse_bool_header(req.get_header("X-NPU-Prune"), true)) {
        p.arm = Arm::A;
    }

    const std::string stages_hdr = req.get_header("X-NPU-Stages");
    if (!stages_hdr.empty()) {
        p.stages = parse_stages(stages_hdr);
    } else {
        p.stages = cfg.default_stages;
    }

    switch (p.arm) {
        case Arm::A:
            // Strict passthrough: NEVER modify request body sent to :8080!
            p.allow_body_mutation = false;
            p.do_route = false;
            p.watch.mode = WatchMode::Off;
            break;
        case Arm::B:
            // Rules only: T2 + template outliers + T3 terms. Pruning never calls the NPU.
            // No T1: the model missed unchanged failures when it was given only a diff.
            p.rules_only = true;
            p.enable_t2 = true;
            p.enable_t3 = true;
            p.allow_body_mutation = true;
            p.do_route = false;
            break;
        case Arm::C:
            // The v31 behavior: NPU scoring, no stubs, no sketching.
            p.v31_compat = true;
            p.allow_body_mutation = true;
            p.prune.rel_peak_min_p = 1e-6;
            p.prune.npu_sketch = false;
            p.prune.t3_pre_keep = false;
            p.prune.question_task_bytes = 180;
            break;
        case Arm::D:
            // Any combination of stages, for experiments. "rules" replaces NPU scoring with the arm B rules.
            if (p.stages.t0) p.enable_t0 = true;
            p.enable_t1 = p.stages.t1;
            p.enable_t2 = p.stages.t2;
            p.enable_t3 = p.stages.t3;
            p.enable_t4 = p.stages.t4;
            if (p.stages.rules) {
                p.rules_only = true;
                p.enable_t2 = true;
                p.enable_t3 = true;
                p.do_route = false;
            }
            if (!stages_hdr.empty()) {
                if (p.stages.t5_active) p.watch.mode = WatchMode::Active;
                else if (p.stages.t5_shadow) p.watch.mode = WatchMode::Shadow;
                else p.watch.mode = WatchMode::Off;
            } else if (p.watch.mode == WatchMode::Off) {
                if (p.stages.t5_active) p.watch.mode = WatchMode::Active;
                else if (p.stages.t5_shadow) p.watch.mode = WatchMode::Shadow;
            }
            p.allow_body_mutation = p.stages.any_body_mutation();
            // For v32 D, turn off legacy rel_peak once T4 anchor/table is active unless caller overrides.
            if (p.enable_t4) {
                p.prune.rel_peak_topk = 0;
            }
            break;
    }

    // Header overrides (apply cleanly for experiments).
    if (const std::string h = req.get_header("X-NPU-Telemetry"); !h.empty()) {
        p.enable_t0 = parse_bool_header(h, p.enable_t0);
    }
    if (const std::string h = req.get_header("X-NPU-Route"); !h.empty()) {
        if (p.arm != Arm::A && p.arm != Arm::B) p.do_route = parse_bool_header(h, p.do_route);
    }
    if (const std::string h = req.get_header("X-NPU-Rubric"); !h.empty()) p.prune.rubric = h;
    if (const std::string h = req.get_header("X-NPU-Force-Keep"); !h.empty()) {
        p.prune.force_keep = parse_bool_header(h, p.prune.force_keep);
    }
    if (const std::string h = req.get_header("X-NPU-Prune-Threshold"); !h.empty()) {
        p.prune.threshold = std::strtod(h.c_str(), nullptr);
    }
    if (const std::string h = req.get_header("X-NPU-Anchor-Cal"); !h.empty()) {
        p.prune.anchor_cal = parse_bool_header(h, p.prune.anchor_cal);
    }
    if (const std::string h = req.get_header("X-NPU-Sketch"); !h.empty()) {
        if (p.arm != Arm::C) p.prune.npu_sketch = parse_bool_header(h, p.prune.npu_sketch);
    }
    if (const std::string h = req.get_header("X-NPU-T3-Pre-Keep"); !h.empty()) {
        if (p.arm != Arm::C) p.prune.t3_pre_keep = parse_bool_header(h, p.prune.t3_pre_keep);
    }
    if (const std::string h = req.get_header("X-NPU-Rel-Peak-Min-P"); !h.empty()) {
        if (p.arm != Arm::C) p.prune.rel_peak_min_p = std::strtod(h.c_str(), nullptr);
    }
    if (const std::string h = req.get_header("X-NPU-Watch"); !h.empty()) {
        if (p.arm != Arm::A) {
            p.watch.mode = parse_watch_mode(h);
            if (p.watch.mode != WatchMode::Off && p.arm == Arm::D) {
                p.allow_body_mutation = true;
            }
        }
    }
    if (const std::string h = req.get_header("X-NPU-Watch-Step-Tokens"); !h.empty()) {
        const long v = std::strtol(h.c_str(), nullptr, 10);
        if (v > 0) p.watch.step_tokens = static_cast<size_t>(v);
    }
    if (const std::string h = req.get_header("X-NPU-Watch-Cusum-H"); !h.empty()) {
        p.watch.cusum_h = std::strtod(h.c_str(), nullptr);
    } else if (const std::string h2 = req.get_header("X-NPU-Watch-H"); !h2.empty()) {
        p.watch.cusum_h = std::strtod(h2.c_str(), nullptr);
    }
    if (const std::string h = req.get_header("X-NPU-Watch-Cusum-Drift"); !h.empty()) {
        p.watch.cusum_drift = std::strtod(h.c_str(), nullptr);
    } else if (const std::string h2 = req.get_header("X-NPU-Watch-Drift"); !h2.empty()) {
        p.watch.cusum_drift = std::strtod(h2.c_str(), nullptr);
    }
    if (const std::string h = req.get_header("X-NPU-Watch-Rubric"); !h.empty()) {
        p.watch.rubric = (http::to_lower(http::trim(h)) == "jp") ? "jp" : "en";
    }
    if (const std::string h = req.get_header("X-NPU-Watch-End-Message"); !h.empty()) {
        p.watch.end_message = http::trim(h);
    }
    if (const std::string h = req.get_header("X-NPU-Watch-Allow-Tools"); !h.empty()) {
        p.watch.allow_tools = parse_bool_header(h, p.watch.allow_tools);
    }
    return p;
}

PruneResult prune_plain_text(GatewayState& st,
                             std::string_view raw,
                             std::string_view raw_path,
                             std::string_view tool_type,
                             std::string_view prev_thinking_tail_200,
                             std::string_view tool_args,
                             std::string_view user_query,
                             const EffectivePolicy& pol,
                             bool piggyback_router,
                             bool was_wrapped_prose = false) {
    PruneResult res;
    res.raw_chars = raw.size();
    res.pruned_chars = raw.size();
    res.text.assign(raw);
    res.action = "full";
    res.raw_path.assign(raw_path);

    const bool use_t2 = pol.enable_t2 && !pol.v31_compat;
    const bool use_t3 = pol.enable_t3 && !pol.v31_compat;
    const bool use_t4 = pol.enable_t4 && !pol.v31_compat;
    const bool use_v31_static_fk = !use_t3; // T3 removes v31 static kJaFatal!

    // A stub promises that the full text can be read back, so no stored copy means no pruning.
    if (use_t2 && raw_path.empty()) {
        res.bypassed = true;
        res.action = "bypass";
        res.bypass_reason = "t2_not_stored";
        return res;
    }

    // T3 empty-anchor guard: if thinking, args, AND extracted terms are ALL empty, send full!
    std::string anchor = use_t3
        ? build_t3_anchor(prev_thinking_tail_200, tool_args, user_query)
        : std::string(user_query);
    std::vector<std::string> anchor_terms;
    if (use_t3) {
        anchor_terms = extract_anchor_terms(anchor);
        if (trim_ws(prev_thinking_tail_200).empty() &&
            trim_ws(tool_args).empty() &&
            anchor_terms.empty()) {
            res.bypassed = true;
            res.action = "bypass";
            res.bypass_reason = "t3_empty_anchor";
            return res;
        }
    }

    // Threshold lookup (T4 calibrated table when enabled).
    double eff_threshold = pol.prune.threshold;
    res.used_threshold = eff_threshold;
    if (use_t4 && st.thresholds.loaded()) {
        const std::string lang = classify_language(raw);
        const ThresholdLookup lk = st.thresholds.lookup(tool_type, lang, pol.prune.threshold);
        res.threshold_key = lk.matched_key;
        if (!lk.allow_prune) {
            res.bypassed = true;
            res.action = "bypass";
            res.bypass_reason = "t4_insufficient_samples:" + lk.matched_key;
            return res;
        }
        eff_threshold = lk.threshold;
        res.used_threshold = eff_threshold;
    }

    const bool use_cal = use_t4 && pol.prune.anchor_cal && !pol.rules_only;
    PruneConfig eff = pol.prune;
    eff.threshold = eff_threshold;
    if (was_wrapped_prose && count_lines(raw) <= 60) {
        eff.header_keep_lines = std::min<size_t>(eff.header_keep_lines, 3);
        eff.tail_keep_lines = std::min<size_t>(eff.tail_keep_lines, 4);
    }
    size_t reserved_slots = 0;
    if (piggyback_router && !pol.rules_only) reserved_slots += 2;
    if (use_cal) reserved_slots += 2;
    if (eff.max_uncertain_spans + reserved_slots > 16) {
        eff.max_uncertain_spans = (16 > reserved_slots) ? (16 - reserved_slots) : 1;
    }

    const auto all_lines = split_lines_preserve(raw);
    auto spans = split_into_spans(raw, eff, use_v31_static_fk);
    res.span_count = spans.size();

    // T3 pre-keep: promote the top-1 rare-term matching span to force_keep
    // BEFORE calling d1 so it is excluded from NPU shared state (kills cross-span bleed!).
    size_t t3_pre_kept_idx = spans.size();
    if (use_t3 && eff.t3_pre_keep && !pol.rules_only && !anchor_terms.empty()) {
        std::vector<bool> tmp_keep(spans.size(), false);
        t3_pre_kept_idx = apply_t3_term_anchor(spans, anchor_terms, tmp_keep);
        if (t3_pre_kept_idx < spans.size() && !spans[t3_pre_kept_idx].force_keep) {
            spans[t3_pre_kept_idx].force_keep = true;
            spans[t3_pre_kept_idx].force_reason = "t3_pre_keep";
        }
    }

    std::vector<size_t> uncertain;
    for (const auto& sp : spans) {
        if (!sp.force_keep) uncertain.push_back(sp.index);
    }
    res.uncertain_count = uncertain.size();

    // Rules only: no NPU call.
    if (pol.rules_only) {
        std::vector<bool> keep(spans.size(), false);
        std::vector<std::string> reasons;
        const size_t kept_mid = apply_rules_keep(spans, anchor_terms, keep, reasons);
        // Safety fallback: if no outlier, rare query term, or rare fatal marker matched in a
        // non-repetitive output, keep all middle spans to avoid blind deletion.
        if (kept_mid == 0) {
            std::fill(keep.begin(), keep.end(), true);
        }
        res.span_logs.reserve(spans.size());
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto& sp = spans[i];
            const double val = keep[i] ? 1.0 : 0.0;
            res.span_logs.push_back(SpanLog{sp.start_line + 1, sp.end_line, val, val, keep[i], sp.force_keep, reasons[i]});
        }
        std::string candidate = reconstruct_text(spans, all_lines, keep, true, raw_path, res.kept_count, res.omitted_ranges);
        if (candidate.size() < raw.size() && res.kept_count < spans.size()) {
            res.text = std::move(candidate);
            res.pruned_chars = res.text.size();
            res.action = "pruned";
        } else {
            res.kept_count = spans.size();
            res.omitted_ranges.clear();
            res.action = "full";
        }
        return res;
    }

    if (uncertain.empty() && !piggyback_router) {
        res.kept_count = spans.size();
        res.bypassed = true;
        res.action = "bypass";
        res.bypass_reason = "all_force_kept";
        for (const auto& sp : spans) {
            res.span_logs.push_back(SpanLog{sp.start_line + 1, sp.end_line, 1.0, 1.0, true, sp.force_keep, sp.force_reason});
        }
        return res;
    }

    std::vector<std::string> qnames;
    const std::string payload = build_systemone_payload(
        spans, uncertain, anchor, eff, piggyback_router, use_cal, qnames);

    struct NpuBusyGuard {
        std::atomic<bool>& flag;
        bool held = false;
        explicit NpuBusyGuard(std::atomic<bool>& f) : flag(f) {
            bool expected = false;
            held = flag.compare_exchange_strong(expected, true);
        }
        ~NpuBusyGuard() { if (held) flag.store(false); }
    } npu_guard(st.store.npu_busy_flag());

    st.stats.npu_calls.fetch_add(1);
    res.npu_called = true;
    res.npu_call_count = 1;
    const auto t0 = std::chrono::steady_clock::now();
    const http::Response npu_resp = http::post_json(
        st.cfg.npu_host, st.cfg.npu_port, st.cfg.npu_path, payload, st.cfg.npu_timeout_ms);
    const auto t1 = std::chrono::steady_clock::now();
    res.npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.stats.npu_us_total.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()));

    if (!npu_resp.ok() || npu_resp.status != 200) {
        res.fallback = true;
        res.error = !npu_resp.error.empty() ? npu_resp.error : ("FLM HTTP " + std::to_string(npu_resp.status));
        res.kept_count = spans.size();
        res.action = "full";
        st.stats.fallbacks.fetch_add(1);
        return res;
    }

    json::Value parsed;
    std::string perr;
    if (!json::parse(npu_resp.body, parsed, perr) || !parsed.is_object()) {
        res.fallback = true;
        res.error = "invalid FLM JSON: " + perr;
        res.kept_count = spans.size();
        res.action = "full";
        st.stats.fallbacks.fetch_add(1);
        return res;
    }

    const json::Value* answers = parsed.get("answers");
    if (!answers || !answers->is_object()) {
        res.fallback = true;
        res.error = "FLM JSON missing answers";
        res.kept_count = spans.size();
        res.action = "full";
        st.stats.fallbacks.fetch_add(1);
        return res;
    }

    if (piggyback_router) {
        parse_router_answers(*answers, res.route);
        if (res.route.ran) st.stats.route_calls.fetch_add(1);
    }

    std::unordered_map<size_t, double> raw_uncertain_prob;
    for (size_t i = 0; i < uncertain.size(); ++i) {
        const json::Value* ans = answers->get(qnames[i]);
        if (!ans || !ans->is_object()) {
            raw_uncertain_prob[uncertain[i]] = 1.0; // fail-safe keep
            continue;
        }
        raw_uncertain_prob[uncertain[i]] = ans->get_number_or("noul", 1.0);
    }
    std::unordered_map<size_t, double> uncertain_prob = raw_uncertain_prob;

    if (use_cal) {
        const auto* apos = answers->get("cal_pos");
        const auto* aneg = answers->get("cal_neg");
        if (apos && apos->is_object() && aneg && aneg->is_object()) {
            res.cal_pos = apos->get_number_or("noul", -1.0);
            res.cal_neg = aneg->get_number_or("noul", -1.0);
            if (res.cal_pos >= 0.0 && res.cal_neg >= 0.0) {
                res.cal_applied = apply_batch_anchor_calibration(res.cal_pos, res.cal_neg, uncertain_prob);
            }
        }
    }

    std::vector<bool> keep(spans.size(), true);
    for (size_t idx : uncertain) {
        keep[idx] = (uncertain_prob[idx] >= eff.threshold);
    }
    if (eff.rel_peak_topk > 0) {
        (void)apply_contrast_relative_peak(uncertain, uncertain_prob, eff.rel_peak_topk, eff.rel_peak_ratio, keep, eff.rel_peak_min_p);
    }
    size_t rescued_idx = spans.size();
    if (use_t3 && t3_pre_kept_idx >= spans.size()) {
        rescued_idx = apply_t3_term_anchor(spans, anchor_terms, keep);
    }

    res.span_logs.reserve(spans.size());
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& sp = spans[i];
        const double sc = sp.force_keep ? 1.0 : uncertain_prob[sp.index];
        const double raw_sc = sp.force_keep ? 1.0 : raw_uncertain_prob[sp.index];
        std::string reason = sp.force_reason;
        if (i == rescued_idx && reason.empty()) reason = "t3_term_anchor";
        res.span_logs.push_back(SpanLog{sp.start_line + 1, sp.end_line, sc, raw_sc, keep[i], sp.force_keep, reason});
    }

    std::string candidate = reconstruct_text(spans, all_lines, keep, use_t2, raw_path, res.kept_count, res.omitted_ranges);
    if (candidate.size() < raw.size() && res.kept_count < spans.size()) {
        res.text = std::move(candidate);
        res.pruned_chars = res.text.size();
        res.action = "pruned";
    } else {
        res.kept_count = spans.size();
        res.omitted_ranges.clear();
        res.action = "full";
    }
    return res;
}

PruneResult process_tool_message(GatewayState& st,
                                 const EffectivePolicy& pol,
                                 const std::string& session_id,
                                 const std::string& tool_call_id,
                                 const std::string& tool_name,
                                 const std::string& tool_args,
                                 const std::string& norm_target,
                                 const std::string& raw,
                                 const std::string& prev_thinking_tail_200,
                                 const std::string& user_query,
                                 const std::unordered_map<std::string, std::string>& present_tool_msgs,
                                 size_t consecutive_streak,
                                 bool piggyback_router,
                                 bool no_cache = false) {
    PruneResult res;
    res.raw_chars = raw.size();
    res.pruned_chars = raw.size();
    res.text = raw;
    res.action = "full";

    const std::string raw_sha = qwen4::npu::Sha256::hex(raw);
    const std::string tool_type = classify_tool_type(tool_name, tool_args);
    const std::string raw_lang = classify_language(raw);
    const size_t raw_lines = count_lines(raw);
    const size_t est_toks = estimate_tokens(raw);

    const bool is_protected_tool = is_protected_instruction_tool(tool_name);
    const bool may_mutate = pol.allow_body_mutation &&
                            (pol.enable_t1 || pol.enable_t2 || pol.enable_t3 || pol.enable_t4 || pol.v31_compat);
    const UntrustedEnvelope ut = (!is_protected_tool && may_mutate)
                                     ? unwrap_untrusted_tool_result(raw)
                                     : UntrustedEnvelope{};
    const std::string& vault_payload = ut.wrapped ? ut.inner : raw;

    // Keep a full copy of whatever may be shortened. Stubs quote line numbers, so the text inside a
    // JSON envelope is stored unescaped (and long lines wrapped), one file per field.
    // field_paths follows the order of extract_json_envelope_targets().
    std::string raw_path;
    std::vector<std::string> field_paths;
    std::vector<std::string> field_wrapped;
    std::vector<bool> field_did_wrap;
    RereadInfo reread;
    if (pol.enable_t0 || pol.enable_t1 || pol.enable_t2 || pol.rules_only) {
        const bool skip_json_unpack =
            is_protected_tool || ((pol.enable_t1 || pol.enable_t2 || pol.rules_only) && is_read_file_tool(tool_name));
        if (!skip_json_unpack && may_mutate) {
            json::Value env;
            std::string jerr;
            if (starts_with_json_object(vault_payload) && json::parse(vault_payload, env, jerr) && env.is_object()) {
                for (const std::string* field : extract_json_envelope_targets(env, pol.prune.min_prune_chars, kMaxJsonFields)) {
                    bool did_wrap = false;
                    std::string wt = wrap_long_lines_utf8(*field, 1800, 320, &did_wrap);
                    field_paths.push_back(st.store.save_raw_output(
                        session_id, tool_call_id + "-" + std::to_string(field_paths.size()), wt));
                    field_wrapped.push_back(std::move(wt));
                    field_did_wrap.push_back(did_wrap);
                }
            }
        }
        raw_path = (field_paths.size() == 1) ? field_paths[0]
                                             : st.store.save_raw_output(session_id, tool_call_id, raw);
        reread = st.store.detect_and_count_reread(session_id, tool_call_id, tool_name, tool_args, norm_target);
        if (reread.newly_counted) {
            st.stats.rereads_detected.fetch_add(1);
        }
    }
    res.raw_path = raw_path;

    auto emit_telemetry = [&](const PruneResult& r) {
        if (!pol.enable_t0) return;
        TelemetryEntry te;
        te.session_id = session_id;
        te.tool_call_id = tool_call_id;
        te.tool_name = tool_name;
        te.tool_type = tool_type;
        te.lang = raw_lang;
        te.tool_args = tool_args;
        te.raw_path = raw_path;
        te.sha256 = raw_sha;
        te.lines = raw_lines;
        te.est_tokens = est_toks;
        te.anchor_keep_p = r.cal_pos;
        te.anchor_drop_p = r.cal_neg;
        te.spans = r.span_logs;
        te.prev_thinking_tail_200 = prev_thinking_tail_200;
        te.mode = pol.mode_label();
        te.action = r.action;
        te.reread_of = reread;
        (void)st.store.append_telemetry(te, true);
    };

    // Strict T0-only / Arm A guarantee: NEVER modify text!
    if (!pol.allow_body_mutation || (!pol.enable_t1 && !pol.enable_t2 && !pol.enable_t3 && !pol.enable_t4 && !pol.v31_compat)) {
        res.bypassed = true;
        res.action = "full";
        emit_telemetry(res);
        return res;
    }

    // Prevent double-transformation if already marked.
    if (is_shortened_output(raw)) {
        res.bypassed = true;
        res.action = "bypass";
        res.bypass_reason = "already_marked";
        st.stats.tool_msgs_bypassed.fetch_add(1);
        return res;
    }

    // Guard: instruction, skill, and schema tools are never diffed, pruned, wrapped, or scored.
    if (is_protected_tool) {
        res.bypassed = true;
        res.action = "bypass";
        res.bypass_reason = "protected_instruction_tool";
        st.stats.tool_msgs_bypassed.fetch_add(1);
        emit_telemetry(res);
        return res;
    }

    // Immutable KV cache lookup keyed by (session_id, tool_call_id, sha256(raw)).
    const std::string cache_key = StateStore::make_cache_key(session_id, tool_call_id, raw_sha);
    if (!no_cache && !tool_call_id.empty()) {
        ImmutableCacheEntry cached;
        if (st.store.cache_get(cache_key, cached)) {
            // A cached diff is only valid while the output it refers to is still in the conversation.
            // History compaction can remove it, and then the full text has to go out again.
            if (cached.action == "diff" &&
                !st.store.is_call_present_full(session_id, cached.diff_base_call_id, present_tool_msgs)) {
                res.text = raw;
                res.action = "full";
                res.pruned_chars = raw.size();
                res.bypassed = true;
                res.bypass_reason = "t1_cache_base_compacted";
                res.cache_hit = true;
                res.raw_path = raw_path;
                st.stats.cache_hits.fetch_add(1);
                return res;
            }
            res.text = std::move(cached.text);
            res.action = std::move(cached.action);
            res.pruned_chars = res.text.size();
            res.span_count = cached.span_count;
            res.kept_count = cached.kept_count;
            res.cache_hit = true;
            res.fallback = cached.was_fallback;
            res.raw_path = std::move(cached.raw_path);
            res.raw_paths = std::move(cached.raw_paths);
            res.diff_base_call_id = std::move(cached.diff_base_call_id);
            res.omitted_ranges = std::move(cached.omitted_ranges);
            st.stats.cache_hits.fetch_add(1);
            return res;
        }
    }

    auto commit_outcome = [&](PruneResult& r) {
        const std::string saved_rp = r.raw_path.empty() ? raw_path : r.raw_path;
        if (!no_cache && !tool_call_id.empty()) {
            st.store.cache_put(cache_key, ImmutableCacheEntry{
                r.text, r.action, r.span_count, r.kept_count, r.fallback,
                saved_rp, r.raw_paths, raw_sha, r.diff_base_call_id, r.omitted_ranges});
        }
        ToolRecord rec;
        rec.session_id = session_id;
        rec.tool_call_id = tool_call_id;
        rec.tool_name = tool_name;
        rec.norm_target = norm_target;
        rec.raw_path = saved_rp;
        rec.raw_paths = r.raw_paths;
        rec.raw_sha256 = raw_sha;
        rec.action = r.action;
        rec.omitted_ranges = r.omitted_ranges;
        st.store.record_tool_outcome(rec, raw);
        emit_telemetry(r);
    };

    // Guard: read_file is NEVER diffed or pruned in T1/T2/Arm B!
    if ((pol.enable_t1 || pol.enable_t2 || pol.rules_only) && is_read_file_tool(tool_name)) {
        res.bypassed = true;
        res.action = "bypass";
        res.bypass_reason = "read_file_guard";
        st.stats.tool_msgs_bypassed.fetch_add(1);
        commit_outcome(res);
        return res;
    }

    // The same call three times in a row: the model may be missing something, so send it in full.
    if ((pol.enable_t1 || pol.rules_only) && !norm_target.empty() && consecutive_streak >= 3) {
        res.bypassed = true;
        res.action = "full";
        res.bypass_reason = "consecutive_streak_3";
        commit_outcome(res);
        return res;
    }

    // T1: compaction-safe line-level diff.
    if (pol.enable_t1 && !norm_target.empty()) {
        // Guards 2 & 3: base must be FULL AND still present in current request messages!
        std::string prev_cid;
        std::string prev_raw;
        if (st.store.find_valid_full_base(session_id, norm_target, tool_call_id, present_tool_msgs,
                                          prev_cid, prev_raw)) {
            const DiffBuildResult dr = build_line_diff(prev_cid, prev_raw, raw, raw_path, 0.40);
            if (dr.usable) {
                res.text = dr.text;
                res.pruned_chars = res.text.size();
                res.action = "diff";
                res.diff_base_call_id = prev_cid;
                st.stats.tool_msgs_diffed.fetch_add(1);
                commit_outcome(res);
                return res;
            }
        }
    }

    // If only T1 was enabled (no T2/T3/T4/v31), stop here and send full.
    if (!pol.v31_compat && !pol.enable_t2 && !pol.enable_t3 && !pol.enable_t4) {
        res.action = "full";
        commit_outcome(res);
        return res;
    }

    // T2 guards (when T2 is active, including Arm B).
    const bool t2_guards = pol.enable_t2 || pol.rules_only;
    if (t2_guards) {
        if (st.store.is_circuit_breaker_open(session_id, pol.prune.max_rereads_breaker)) {
            res.bypassed = true;
            res.action = "bypass";
            res.bypass_reason = "t2_reread_circuit_breaker";
            st.stats.tool_msgs_circuit_broken.fetch_add(1);
            st.stats.tool_msgs_bypassed.fetch_add(1);
            commit_outcome(res);
            return res;
        }
        if (is_unified_diff(raw)) {
            res.bypassed = true;
            res.action = "bypass";
            res.bypass_reason = "t2_unified_diff";
            st.stats.tool_msgs_bypassed.fetch_add(1);
            commit_outcome(res);
            return res;
        }
        if (est_toks < pol.prune.min_prune_tokens) {
            res.bypassed = true;
            res.action = "bypass";
            res.bypass_reason = "t2_under_min_tokens";
            st.stats.tool_msgs_bypassed.fetch_add(1);
            commit_outcome(res);
            return res;
        }
    } else {
        // Legacy v31 short-output bypass (chars).
        if (raw.size() < pol.prune.min_prune_chars) {
            res.bypassed = true;
            res.action = "bypass";
            res.bypass_reason = "v31_short_chars";
            st.stats.tool_msgs_bypassed.fetch_add(1);
            commit_outcome(res);
            return res;
        }
    }

    // JSON envelopes (plain or inside <untrusted_tool_result>) such as
    // {"output":"...","exit_code":0}, {"results":[{"content":"..."}]}, or {"data":{"web":[...]}}.
    if (starts_with_json_object(vault_payload)) {
        json::Value env;
        std::string jerr;
        if (json::parse(vault_payload, env, jerr) && env.is_object()) {
            auto targets = extract_json_envelope_targets(env, pol.prune.min_prune_chars, kMaxJsonFields);
            bool any_changed = false;
            if (!targets.empty()) {
                bool all_bypassed = true;
                std::vector<std::string> used_stub_paths;
                for (size_t ti = 0; ti < targets.size(); ++ti) {
                    std::string* field = targets[ti];
                    bool did_wrap = false;
                    std::string wrapped_t;
                    std::string_view input_view;
                    if (ti < field_wrapped.size()) {
                        input_view = field_wrapped[ti];
                        did_wrap = field_did_wrap[ti];
                    } else {
                        wrapped_t = wrap_long_lines_utf8(*field, 1800, 320, &did_wrap);
                        input_view = wrapped_t;
                    }
                    const std::string field_rp = (ti < field_paths.size()) ? field_paths[ti] : std::string{};
                    PruneResult sub = prune_plain_text(
                        st, input_view, field_rp, tool_type, prev_thinking_tail_200, tool_args,
                        user_query, pol, piggyback_router && (ti == 0), did_wrap);
                    res.span_count += sub.span_count;
                    res.uncertain_count += sub.uncertain_count;
                    res.kept_count += sub.kept_count;
                    res.npu_ms += sub.npu_ms;
                    if (sub.npu_called) {
                        res.npu_called = true;
                        res.npu_call_count += sub.npu_call_count;
                    }
                    if (sub.cal_applied) res.cal_applied = true;
                    if (sub.cal_pos >= 0.0) res.cal_pos = sub.cal_pos;
                    if (sub.cal_neg >= 0.0) res.cal_neg = sub.cal_neg;
                    res.used_threshold = sub.used_threshold;
                    res.threshold_key = sub.threshold_key;
                    if (!sub.bypassed) all_bypassed = false;
                    if (sub.fallback) {
                        res.fallback = true;
                        if (res.error.empty()) res.error = sub.error;
                    }
                    if (sub.route.ran && !res.route.ran) res.route = sub.route;
                    if (targets.size() == 1) {
                        res.span_logs = std::move(sub.span_logs);
                        res.omitted_ranges = std::move(sub.omitted_ranges);
                    }
                    if (sub.action == "pruned" && sub.text.size() < field->size()) {
                        *field = std::move(sub.text);
                        any_changed = true;
                        if (!field_rp.empty()) used_stub_paths.push_back(field_rp);
                    }
                }
                res.bypassed = all_bypassed;
                if (any_changed) {
                    const std::string candidate_inner = json::dump(env);
                    std::string candidate = ut.wrapped
                                                ? (ut.prefix + candidate_inner + ut.suffix)
                                                : candidate_inner;
                    if (candidate.size() < raw.size()) {
                        res.text = std::move(candidate);
                        res.pruned_chars = res.text.size();
                        res.action = "pruned";
                        if (used_stub_paths.size() == 1) res.raw_path = used_stub_paths[0];
                        res.raw_paths = std::move(used_stub_paths);
                        st.stats.tool_msgs_pruned.fetch_add(1);
                        commit_outcome(res);
                        return res;
                    }
                    any_changed = false;
                }
            }

            // Fallback inside JSON object when no field could be line-pruned: try item-level
            // pruning on arrays of >= 6 objects (e.g. search results with short snippets).
            if (!any_changed && t2_guards) {
                if (json::Value* arr = find_object_array_for_item_prune(env, 6)) {
                    const bool use_t3_items = pol.enable_t3 && !pol.v31_compat;
                    const std::string item_anchor = use_t3_items
                        ? build_t3_anchor(prev_thinking_tail_200, tool_args, user_query)
                        : user_query;
                    const std::vector<std::string> item_terms = extract_anchor_terms(item_anchor);
                    const ItemPruneResult ipr = prune_json_object_array_steelman(
                        *arr, item_terms, [&](std::string_view vtext) {
                            return st.store.save_raw_output(session_id, tool_call_id + "_items", vtext);
                        });
                    if (ipr.pruned) {
                        const std::string candidate_inner = json::dump(env);
                        std::string candidate = ut.wrapped
                                                    ? (ut.prefix + candidate_inner + ut.suffix)
                                                    : candidate_inner;
                        if (candidate.size() < raw.size()) {
                            res.text = std::move(candidate);
                            res.pruned_chars = res.text.size();
                            res.action = "pruned";
                            res.bypassed = false;
                            res.raw_path = ipr.saved_path;
                            res.raw_paths = {ipr.saved_path};
                            res.span_count = ipr.total_items;
                            res.kept_count = ipr.kept_items;
                            res.omitted_ranges = ipr.omitted_ranges;
                            st.stats.tool_msgs_pruned.fetch_add(1);
                            commit_outcome(res);
                            return res;
                        }
                    }
                }
            }
            commit_outcome(res);
            return res;
        }
    }

    bool plain_did_wrap = false;
    std::string plain_wrapped;
    std::string_view plain_input = vault_payload;
    std::string plain_raw_path = raw_path;
    if (may_mutate) {
        plain_wrapped = wrap_long_lines_utf8(vault_payload, 1800, 320, &plain_did_wrap);
        if (ut.wrapped || plain_did_wrap) {
            plain_input = plain_wrapped;
            if (pol.enable_t0 || pol.enable_t1 || pol.enable_t2 || pol.rules_only) {
                plain_raw_path = st.store.save_raw_output(session_id, tool_call_id, plain_wrapped);
            }
        }
    }
    res = prune_plain_text(st, plain_input, plain_raw_path, tool_type, prev_thinking_tail_200,
                           tool_args, user_query, pol, piggyback_router, plain_did_wrap);
    res.raw_chars = raw.size();
    if (res.action == "pruned") {
        std::string candidate = ut.wrapped ? (ut.prefix + res.text + ut.suffix) : res.text;
        if (candidate.size() < raw.size()) {
            res.text = std::move(candidate);
            res.pruned_chars = res.text.size();
            res.raw_path = plain_raw_path;
            st.stats.tool_msgs_pruned.fetch_add(1);
        } else {
            res.text = raw;
            res.pruned_chars = raw.size();
            res.action = "full";
            res.omitted_ranges.clear();
        }
    } else {
        res.text = raw;
        res.pruned_chars = raw.size();
    }
    commit_outcome(res);
    return res;
}

RouteDecision run_router_only(GatewayState& st, std::string_view user_query, double& out_ms, bool& out_fallback) {
    RouteDecision rd;
    out_ms = 0.0;
    out_fallback = false;
    if (user_query.empty()) return rd;

    const std::string payload = build_router_only_payload(user_query, st.cfg.prune.model_tag);
    st.stats.npu_calls.fetch_add(1);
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
        parse_router_answers(*answers, rd);
        if (rd.ran) st.stats.route_calls.fetch_add(1);
    }
    return rd;
}

std::string build_upstream_request(const GatewayConfig& cfg,
                                   const IncomingRequest& req,
                                   const std::string& forward_body) {
    std::string up_req;
    up_req.reserve(forward_body.size() + 512);
    up_req += req.method + " " + req.target + " HTTP/1.1\r\n";
    up_req += "Host: " + cfg.llm_host + ":" + std::to_string(cfg.llm_port) + "\r\n";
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
    return up_req;
}

void proxy_to_llm_passthrough(GatewayState& st,
                              int client_fd,
                              const IncomingRequest& req,
                              const std::string& forward_body,
                              const std::vector<std::pair<std::string, std::string>>& debug_headers,
                              const std::string& capture_session_id = {}) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(st.cfg.llm_timeout_ms);
    std::string err;
    const int up_fd = http::connect_with_timeout(st.cfg.llm_host, st.cfg.llm_port, deadline, err);
    if (up_fd < 0) {
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"upstream llama-server unavailable: " + err + "\"}}",
                             debug_headers);
        return;
    }

    const std::string up_req = build_upstream_request(st.cfg, req, forward_body);
    if (!http::write_all(up_fd, up_req.data(), up_req.size(), deadline, err)) {
        ::close(up_fd);
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"failed sending to llama-server\"}}",
                             debug_headers);
        return;
    }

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
    buf.erase(0, hdr_end + 4);

    bool is_chunked = false;
    bool is_sse = false;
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
                    const std::string lv = http::to_lower(http::trim(line.substr(colon + 1)));
                    if (lk == "connection" || lk == "keep-alive") drop = true;
                    if (lk == "transfer-encoding" && lv.find("chunked") != std::string::npos) is_chunked = true;
                    if (lk == "content-type" && lv.find("text/event-stream") != std::string::npos) is_sse = true;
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

    if (!http::write_all(client_fd, out_hdr.data(), out_hdr.size(), deadline, err)) {
        ::close(up_fd);
        return;
    }

    // Passively capture assistant thinking tail for T0/T3 without modifying a single forwarded byte!
    IncrementalChunkDecoder cdec;
    SseChatAccumulator sse_acc;
    std::string raw_json_cap;
    const bool capture = !capture_session_id.empty();
    auto observe_bytes = [&](std::string_view chunk) {
        if (!capture || chunk.empty()) return;
        if (is_sse) {
            std::string decoded;
            if (is_chunked) {
                cdec.feed(chunk, decoded);
            } else {
                decoded.assign(chunk);
            }
            std::string rdelta;
            bool ended = false;
            if (!decoded.empty()) sse_acc.feed(decoded, rdelta, ended);
        } else if (raw_json_cap.size() < 2u * 1024u * 1024u) {
            std::string decoded;
            if (is_chunked) {
                cdec.feed(chunk, decoded);
                raw_json_cap += decoded;
            } else {
                raw_json_cap.append(chunk);
            }
        }
    };

    if (!buf.empty()) {
        observe_bytes(buf);
        if (!http::write_all(client_fd, buf.data(), buf.size(), deadline, err)) {
            ::close(up_fd);
            return;
        }
    }

    char tmp[8192];
    while (true) {
        const ssize_t n = http::read_some(up_fd, tmp, sizeof(tmp), deadline, err);
        if (n <= 0) break;
        observe_bytes(std::string_view(tmp, static_cast<size_t>(n)));
        if (!http::write_all(client_fd, tmp, static_cast<size_t>(n), deadline, err)) break;
    }
    ::close(up_fd);

    if (capture) {
        if (is_sse) {
            if (!sse_acc.reasoning_content().empty()) {
                st.store.set_last_thinking_tail(capture_session_id, sse_acc.reasoning_content());
            } else {
                const std::string th = extract_think_tag_content(sse_acc.content());
                if (!th.empty()) st.store.set_last_thinking_tail(capture_session_id, th);
            }
        } else if (!raw_json_cap.empty()) {
            json::Value resp_j;
            std::string jerr;
            if (json::parse(raw_json_cap, resp_j, jerr) && resp_j.is_object()) {
                if (const auto* ch = resp_j.get("choices"); ch && ch->is_array() && !ch->arr_val.empty()) {
                    const auto* msg = ch->arr_val[0].get("message");
                    if (msg && msg->is_object()) {
                        std::string th = msg->get_string_or("reasoning_content");
                        if (th.empty()) th = extract_think_tag_content(msg->get_string_or("content"));
                        if (!th.empty()) st.store.set_last_thinking_tail(capture_session_id, th);
                    }
                }
            }
        }
    }
}

// T5 watched relay: injects reasoning_control=true & stream=true upstream,
// runs non-blocking CUSUM watcher on XDNA 2 NPU, fires /v1/chat/completions/control once if active.
void proxy_to_llm_with_watcher(GatewayState& st,
                               int client_fd,
                               const IncomingRequest& req,
                               json::Value& body,
                               bool client_wants_stream,
                               bool has_tools,
                               const std::string& session_id,
                               const std::string& user_query,
                               const EffectivePolicy& pol,
                               size_t base_npu_calls,
                               double base_npu_ms,
                               std::vector<std::pair<std::string, std::string>> debug_headers) {
    st.stats.watch_requests.fetch_add(1);
    body.set("reasoning_control", json::Value::make_bool(true));
    body.set("stream", json::Value::make_bool(true));
    if (pol.watch.mode == WatchMode::Active && !body.get("reasoning_budget_message")) {
        const std::string end_msg = resolve_watch_end_message(pol.watch.end_message, user_query);
        if (!end_msg.empty()) {
            body.set("reasoning_budget_message", json::Value::make_string(end_msg));
        }
    }
    if (!client_wants_stream) {
        // Ensure upstream SSE includes final usage chunk when reassembling non-streaming JSON!
        if (json::Value* so = body.get_mut("stream_options"); so && so->is_object()) {
            so->set("include_usage", json::Value::make_bool(true));
        } else {
            json::Value new_so = json::Value::make_object();
            new_so.set("include_usage", json::Value::make_bool(true));
            body.set("stream_options", std::move(new_so));
        }
    }
    const std::string forward_body = json::dump(body);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(st.cfg.llm_timeout_ms);
    std::string err;
    const int up_fd = http::connect_with_timeout(st.cfg.llm_host, st.cfg.llm_port, deadline, err);
    if (up_fd < 0) {
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"upstream llama-server unavailable: " + err + "\"}}",
                             debug_headers);
        return;
    }

    const std::string up_req = build_upstream_request(st.cfg, req, forward_body);
    if (!http::write_all(up_fd, up_req.data(), up_req.size(), deadline, err)) {
        ::close(up_fd);
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             "{\"error\":{\"message\":\"failed sending to llama-server\"}}",
                             debug_headers);
        return;
    }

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
    buf.erase(0, hdr_end + 4);

    int status_code = 200;
    bool is_chunked = false;
    bool is_sse = false;
    std::string out_hdr;
    out_hdr.reserve(raw_hdr.size() + 256);
    {
        size_t pos = 0;
        bool first = true;
        while (pos <= raw_hdr.size()) {
            const size_t next = raw_hdr.find("\r\n", pos);
            const std::string line = raw_hdr.substr(pos, (next == std::string::npos) ? std::string::npos : next - pos);
            bool drop = false;
            if (first) {
                const size_t sp = line.find(' ');
                if (sp != std::string::npos) status_code = std::atoi(line.c_str() + sp + 1);
            } else {
                const size_t colon = line.find(':');
                if (colon != std::string::npos) {
                    const std::string lk = http::to_lower(http::trim(line.substr(0, colon)));
                    const std::string lv = http::to_lower(http::trim(line.substr(colon + 1)));
                    if (lk == "connection" || lk == "keep-alive") drop = true;
                    if (lk == "transfer-encoding" && lv.find("chunked") != std::string::npos) is_chunked = true;
                    if (lk == "content-type" && lv.find("text/event-stream") != std::string::npos) is_sse = true;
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

    // If upstream didn't return 200 SSE (e.g. error JSON), forward verbatim.
    if (status_code != 200 || !is_sse) {
        out_hdr += "\r\nConnection: close";
        for (const auto& kv : debug_headers) out_hdr += "\r\n" + kv.first + ": " + kv.second;
        out_hdr += "\r\n\r\n";
        (void)http::write_all(client_fd, out_hdr.data(), out_hdr.size(), deadline, err);
        if (!buf.empty()) (void)http::write_all(client_fd, buf.data(), buf.size(), deadline, err);
        char tmp[8192];
        while (true) {
            const ssize_t n = http::read_some(up_fd, tmp, sizeof(tmp), deadline, err);
            if (n <= 0) break;
            if (!http::write_all(client_fd, tmp, static_cast<size_t>(n), deadline, err)) break;
        }
        ::close(up_fd);
        return;
    }

    // For streaming clients, send headers immediately for zero-latency SSE relay.
    if (client_wants_stream) {
        out_hdr += "\r\nConnection: close";
        out_hdr += "\r\nX-NPU-Watch-Mode: " + watch_mode_name(pol.watch.mode);
        for (const auto& kv : debug_headers) out_hdr += "\r\n" + kv.first + ": " + kv.second;
        out_hdr += "\r\n\r\n";
        if (!http::write_all(client_fd, out_hdr.data(), out_hdr.size(), deadline, err)) {
            ::close(up_fd);
            return;
        }
    }

    ReasoningWatcher watcher(
        pol.watch, session_id, user_query, has_tools,
        st.cfg.llm_host, st.cfg.llm_port,
        st.cfg.npu_host, st.cfg.npu_port, st.cfg.npu_path, st.cfg.npu_timeout_ms,
        st.cfg.prune.model_tag,
        &st.store.npu_busy_flag());

    IncrementalChunkDecoder cdec;
    SseChatAccumulator acc;

    auto feed_stream_chunk = [&](std::string_view raw_chunk) {
        if (raw_chunk.empty()) return;
        std::string decoded;
        if (is_chunked) {
            cdec.feed(raw_chunk, decoded);
        } else {
            decoded.assign(raw_chunk);
        }
        if (decoded.empty()) return;
        std::string rdelta;
        bool reasoning_ended = false;
        acc.feed(decoded, rdelta, reasoning_ended);
        if (!acc.completion_id().empty()) {
            watcher.set_completion_id(acc.completion_id());
        }
        if (!rdelta.empty()) {
            // llama-server streams 1 non-empty delta.reasoning_content SSE chunk per token (exact!).
            watcher.on_reasoning_delta(rdelta, acc.reasoning_chunks(), acc.reasoning_content());
        }
        if (reasoning_ended) {
            watcher.on_reasoning_ended();
        }
    };

    bool write_ok = true;
    if (!buf.empty()) {
        feed_stream_chunk(buf);
        if (client_wants_stream) {
            write_ok = http::write_all(client_fd, buf.data(), buf.size(), deadline, err);
        }
    }

    char tmp[8192];
    while (write_ok) {
        const ssize_t n = http::read_some(up_fd, tmp, sizeof(tmp), deadline, err);
        if (n <= 0) break;
        const std::string_view sv(tmp, static_cast<size_t>(n));
        feed_stream_chunk(sv);
        if (client_wants_stream) {
            write_ok = http::write_all(client_fd, tmp, static_cast<size_t>(n), deadline, err);
        }
    }
    ::close(up_fd);

    if (client_wants_stream) {
        // Close client socket first so streaming client receives EOF with zero wait on trailing NPU call!
        ::shutdown(client_fd, SHUT_WR);
    }

    watcher.set_total_tokens(acc.reasoning_chunks() > 0 ? acc.reasoning_chunks() : estimate_tokens(acc.reasoning_content()));
    const bool has_ufffd =
        (acc.reasoning_content().find("\xEF\xBF\xBD") != std::string::npos) ||
        (acc.content().find("\xEF\xBF\xBD") != std::string::npos);
    watcher.set_has_ufffd(has_ufffd);
    watcher.stop_and_join();

    if (!acc.reasoning_content().empty()) {
        st.store.set_last_thinking_tail(session_id, acc.reasoning_content());
    }
    const WatchSummary ws = watcher.summary();
    if (ws.npu_calls > 0) {
        st.stats.npu_calls.fetch_add(ws.npu_calls);
        st.stats.npu_us_total.fetch_add(static_cast<uint64_t>(ws.npu_ms * 1000.0));
    }
    if (ws.triggered) st.stats.watch_triggers.fetch_add(1);
    if (ws.control_sent) st.stats.watch_controls_sent.fetch_add(1);
    (void)st.store.append_watch_log(watcher.to_log_json());

    if (!client_wants_stream && !acc.saw_done()) {
        send_simple_response(client_fd, 502, "Bad Gateway", "application/json",
                             acc.error_json().empty()
                                 ? "{\"error\":{\"message\":\"llama-server closed the stream early\"}}"
                                 : acc.error_json(),
                             debug_headers);
        return;
    }
    if (!client_wants_stream) {
        // Update X-NPU-Calls / X-NPU-Ms to include watcher NPU calls cleanly.
        bool saw_calls = false, saw_ms = false;
        for (auto& kv : debug_headers) {
            if (kv.first == "X-NPU-Calls") {
                kv.second = std::to_string(base_npu_calls + ws.npu_calls);
                saw_calls = true;
            } else if (kv.first == "X-NPU-Ms") {
                kv.second = std::to_string(base_npu_ms + ws.npu_ms);
                saw_ms = true;
            }
        }
        if (!saw_calls) debug_headers.emplace_back("X-NPU-Calls", std::to_string(base_npu_calls + ws.npu_calls));
        if (!saw_ms) debug_headers.emplace_back("X-NPU-Ms", std::to_string(base_npu_ms + ws.npu_ms));
        debug_headers.emplace_back("X-NPU-Watch-Mode", watch_mode_name(ws.mode));
        debug_headers.emplace_back("X-NPU-Watch-Triggered", ws.triggered ? "1" : "0");
        debug_headers.emplace_back("X-NPU-Watch-Checks", std::to_string(ws.checks));
        debug_headers.emplace_back("X-NPU-Watch-Max-S", std::to_string(ws.max_s));
        debug_headers.emplace_back("X-NPU-Watch-Control-Sent", ws.control_sent ? "1" : "0");
        debug_headers.emplace_back("X-NPU-Watch-Has-Ufffd", ws.has_ufffd ? "1" : "0");
        debug_headers.emplace_back("X-NPU-Watch-Completion-Id", ws.completion_id);
        send_simple_response(client_fd, 200, "OK", "application/json",
                             acc.to_completion_json(), debug_headers);
    }
}

void handle_stats(GatewayState& st, int fd) {
    json::Value v = json::Value::make_object();
    v.set("version", json::Value::make_string("v32"));
    v.set("requests", json::Value::make_int(static_cast<int64_t>(st.stats.requests.load())));
    v.set("chat_requests", json::Value::make_int(static_cast<int64_t>(st.stats.chat_requests.load())));
    v.set("prune_requests", json::Value::make_int(static_cast<int64_t>(st.stats.prune_requests.load())));
    v.set("tool_msgs_seen", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_seen.load())));
    v.set("tool_msgs_pruned", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_pruned.load())));
    v.set("tool_msgs_diffed", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_diffed.load())));
    v.set("tool_msgs_bypassed", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_bypassed.load())));
    v.set("tool_msgs_circuit_broken", json::Value::make_int(static_cast<int64_t>(st.stats.tool_msgs_circuit_broken.load())));
    v.set("rereads_detected", json::Value::make_int(static_cast<int64_t>(st.stats.rereads_detected.load())));
    v.set("cache_hits", json::Value::make_int(static_cast<int64_t>(st.stats.cache_hits.load())));
    v.set("cache_entries", json::Value::make_int(static_cast<int64_t>(st.store.cache_size())));
    v.set("npu_calls", json::Value::make_int(static_cast<int64_t>(st.stats.npu_calls.load())));
    v.set("fallbacks", json::Value::make_int(static_cast<int64_t>(st.stats.fallbacks.load())));
    v.set("route_calls", json::Value::make_int(static_cast<int64_t>(st.stats.route_calls.load())));
    v.set("watch_requests", json::Value::make_int(static_cast<int64_t>(st.stats.watch_requests.load())));
    v.set("watch_triggers", json::Value::make_int(static_cast<int64_t>(st.stats.watch_triggers.load())));
    v.set("watch_controls_sent", json::Value::make_int(static_cast<int64_t>(st.stats.watch_controls_sent.load())));
    v.set("raw_chars_total", json::Value::make_int(static_cast<int64_t>(st.stats.raw_chars_total.load())));
    v.set("out_chars_total", json::Value::make_int(static_cast<int64_t>(st.stats.out_chars_total.load())));
    v.set("npu_ms_total", json::Value::make_number(static_cast<double>(st.stats.npu_us_total.load()) / 1000.0));
    v.set("thresholds_loaded", json::Value::make_bool(st.thresholds.loaded()));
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

    EffectivePolicy pol = resolve_policy(st.cfg, req);
    if (const auto* t = body.get("threshold"); t && t->is_number()) pol.prune.threshold = t->num_val;
    if (const auto* r = body.get("rubric"); r && r->is_string()) pol.prune.rubric = r->str_val;
    if (const auto* fk = body.get("force_keep"); fk && fk->is_bool()) pol.prune.force_keep = fk->bool_val;
    if (const auto* ac = body.get("anchor_cal"); ac && ac->is_bool()) pol.prune.anchor_cal = ac->bool_val;

    const std::string raw = body.get_string_or("state");
    const std::string query = body.get_string_or("query");
    const std::string thinking = body.get_string_or("prev_thinking_tail_200");
    const std::string tool_name = body.get_string_or("tool_name", "terminal");
    const std::string tool_args = body.get_string_or("tool_args");
    const std::string session_id = body.get_string_or("session_id", session_id_of(req));
    const std::string tool_call_id = body.get_string_or("tool_call_id", "direct_call");
    const bool route = body.get_bool_or("route", false);
    const bool no_cache = body.get_bool_or("no_cache", false);

    std::unordered_map<std::string, std::string> empty_present;
    const PruneResult pr = process_tool_message(
        st, pol, session_id, tool_call_id, tool_name, tool_args,
        normalize_tool_target(tool_name, tool_args), raw, thinking, query,
        empty_present, 1, route, no_cache);

    st.stats.raw_chars_total.fetch_add(pr.raw_chars);
    st.stats.out_chars_total.fetch_add(pr.pruned_chars);

    json::Value out = json::Value::make_object();
    out.set("pruned_text", json::Value::make_string(pr.text));
    out.set("action", json::Value::make_string(pr.action));
    out.set("raw_chars", json::Value::make_int(static_cast<int64_t>(pr.raw_chars)));
    out.set("pruned_chars", json::Value::make_int(static_cast<int64_t>(pr.pruned_chars)));
    out.set("span_count", json::Value::make_int(static_cast<int64_t>(pr.span_count)));
    out.set("uncertain_count", json::Value::make_int(static_cast<int64_t>(pr.uncertain_count)));
    out.set("kept_count", json::Value::make_int(static_cast<int64_t>(pr.kept_count)));
    out.set("bypassed", json::Value::make_bool(pr.bypassed));
    if (!pr.bypass_reason.empty()) out.set("bypass_reason", json::Value::make_string(pr.bypass_reason));
    out.set("cache_hit", json::Value::make_bool(pr.cache_hit));
    out.set("fallback", json::Value::make_bool(pr.fallback));
    out.set("npu_called", json::Value::make_bool(pr.npu_called));
    out.set("used_threshold", json::Value::make_number(pr.used_threshold));
    out.set("threshold_key", json::Value::make_string(pr.threshold_key));
    out.set("cal_applied", json::Value::make_bool(pr.cal_applied));
    if (pr.cal_pos >= 0.0) out.set("cal_pos", json::Value::make_number(pr.cal_pos));
    if (pr.cal_neg >= 0.0) out.set("cal_neg", json::Value::make_number(pr.cal_neg));
    out.set("npu_ms", json::Value::make_number(pr.npu_ms));
    if (!pr.error.empty()) out.set("error", json::Value::make_string(pr.error));
    send_simple_response(fd, 200, "OK", "application/json", json::dump(out));
}

// True when the request switches the model's reasoning off.
bool thinking_disabled(const json::Value& body) {
    for (const char* key : {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
        if (body.get_number_or(key, -1.0) == 0.0) return true;
    }
    if (const json::Value* re = body.get("reasoning_effort"); re && re->is_string()) {
        const std::string lv = http::to_lower(http::trim(re->str_val));
        if (lv == "none" || lv == "off") return true;
    }
    const json::Value* kwargs = body.get("chat_template_kwargs");
    return kwargs && !kwargs->get_bool_or("enable_thinking", true);
}

void handle_chat_completions(GatewayState& st, int fd, const IncomingRequest& req) {
    st.stats.chat_requests.fetch_add(1);

    EffectivePolicy pol = resolve_policy(st.cfg, req);
    const bool debug = parse_bool_header(req.get_header("X-NPU-Debug"), false);
    const std::string session_id = session_id_of(req);

    std::vector<std::pair<std::string, std::string>> dbg;
    if (debug) {
        dbg.emplace_back("X-NPU-Arm-Active", arm_name(pol.arm));
        dbg.emplace_back("X-NPU-Mode", pol.mode_label());
    }

    // Strict Arm A (or D with t0-only and no watch): byte-for-byte zero-modification passthrough!
    if (!pol.allow_body_mutation) {
        if (pol.enable_t0) {
            json::Value ro_body;
            std::string perr;
            if (json::parse(req.body, ro_body, perr) && ro_body.is_object()) {
                if (const json::Value* msgs = ro_body.get("messages"); msgs && msgs->is_array()) {
                    const HistoryContext hctx = analyze_history(*msgs);
                    const std::string stored_thinking = st.store.get_last_thinking_tail(session_id);
                    for (size_t i = 0; i < msgs->arr_val.size(); ++i) {
                        const auto& m = msgs->arr_val[i];
                        if (!m.is_object() || m.get_string_or("role") != "tool") continue;
                        const std::string tcid = m.get_string_or("tool_call_id");
                        const std::string content = message_content_to_string(m.get("content"));
                        ToolCallMeta meta;
                        if (auto it = hctx.call_meta_by_id.find(tcid); it != hctx.call_meta_by_id.end()) {
                            meta = it->second;
                        }
                        const std::string th = !hctx.prev_thinking_at[i].empty()
                                                   ? hctx.prev_thinking_at[i]
                                                   : stored_thinking;
                        const std::string raw_sha = qwen4::npu::Sha256::hex(content);
                        const std::string rp = st.store.save_raw_output(session_id, tcid, content);
                        const RereadInfo rr = st.store.detect_and_count_reread(
                            session_id, tcid, meta.tool_name, meta.tool_args, meta.norm_target);
                        if (rr.newly_counted) st.stats.rereads_detected.fetch_add(1);
                        TelemetryEntry te;
                        te.session_id = session_id;
                        te.tool_call_id = tcid;
                        te.tool_name = meta.tool_name;
                        te.tool_type = classify_tool_type(meta.tool_name, meta.tool_args);
                        te.lang = classify_language(content);
                        te.tool_args = meta.tool_args;
                        te.raw_path = rp;
                        te.sha256 = raw_sha;
                        te.lines = count_lines(content);
                        te.est_tokens = estimate_tokens(content);
                        te.prev_thinking_tail_200 = th;
                        te.mode = pol.mode_label();
                        te.action = "full";
                        te.reread_of = rr;
                        (void)st.store.append_telemetry(te, true);
                    }
                }
            }
        }
        if (debug) {
            dbg.emplace_back("X-NPU-Stubs", "");
            dbg.emplace_back("X-NPU-Stubs-Count", "0");
            dbg.emplace_back("X-NPU-Calls", "0");
            dbg.emplace_back("X-NPU-Ms", "0");
        }
        proxy_to_llm_passthrough(st, fd, req, req.body, dbg, pol.enable_t0 ? session_id : std::string{});
        return;
    }

    json::Value body;
    std::string err;
    if (!json::parse(req.body, body, err) || !body.is_object()) {
        proxy_to_llm_passthrough(st, fd, req, req.body, dbg);
        return;
    }

    // Without reasoning the model reported removed lines of a diff as current (3 of 3 runs).
    if (thinking_disabled(body)) pol.enable_t1 = false;

    const json::Value* msgs_ro = body.get("messages");
    const std::string user_query = msgs_ro ? extract_last_user_query(*msgs_ro) : std::string{};
    const HistoryContext hctx = msgs_ro ? analyze_history(*msgs_ro) : HistoryContext{};
    const std::string stored_thinking = st.store.get_last_thinking_tail(session_id);
    const bool has_tools = (body.get("tools") && body.get("tools")->is_array() && !body.get("tools")->arr_val.empty());
    const bool client_wants_stream = body.get_bool_or("stream", false);

    bool modified = false;
    bool any_fallback = false;
    bool any_cache_hit = false;
    size_t raw_chars_sum = 0;
    size_t out_chars_sum = 0;
    size_t spans_sum = 0;
    size_t kept_sum = 0;
    size_t npu_calls_sum = 0;
    double npu_ms_sum = 0.0;
    std::vector<std::string> stub_paths;
    RouteDecision rd;

    if (pol.enable_t1 || pol.enable_t2 || pol.enable_t3 || pol.enable_t4 || pol.v31_compat) {
        if (json::Value* msgs = body.get_mut("messages"); msgs && msgs->is_array()) {
            ssize_t last_tool_idx = -1;
            for (size_t i = 0; i < msgs->arr_val.size(); ++i) {
                if (msgs->arr_val[i].is_object() && msgs->arr_val[i].get_string_or("role") == "tool") {
                    last_tool_idx = static_cast<ssize_t>(i);
                }
            }
            for (size_t i = 0; i < msgs->arr_val.size(); ++i) {
                auto& m = msgs->arr_val[i];
                if (!m.is_object() || m.get_string_or("role") != "tool") continue;
                json::Value* content = m.get_mut("content");
                if (!content) continue;
                const std::string tcid = m.get_string_or("tool_call_id");
                ToolCallMeta meta;
                if (auto it = hctx.call_meta_by_id.find(tcid); it != hctx.call_meta_by_id.end()) {
                    meta = it->second;
                }
                const std::string th = !hctx.prev_thinking_at[i].empty()
                                           ? hctx.prev_thinking_at[i]
                                           : stored_thinking;
                const bool piggyback = pol.do_route && !rd.ran && !pol.rules_only &&
                                       (static_cast<ssize_t>(i) == last_tool_idx);

                auto apply_to_str = [&](std::string& target, const std::string& key_id, bool do_pb) {
                    st.stats.tool_msgs_seen.fetch_add(1);
                    PruneResult pr = process_tool_message(
                        st, pol, session_id, key_id, meta.tool_name, meta.tool_args,
                        meta.norm_target, target, th, user_query,
                        hctx.present_tool_msgs, hctx.consecutive_streak_at[i], do_pb);
                    raw_chars_sum += pr.raw_chars;
                    out_chars_sum += pr.pruned_chars;
                    spans_sum += pr.span_count;
                    kept_sum += pr.kept_count;
                    npu_calls_sum += pr.npu_call_count;
                    npu_ms_sum += pr.npu_ms;
                    if (pr.fallback) any_fallback = true;
                    if (pr.cache_hit) any_cache_hit = true;
                    if (pr.route.ran) rd = pr.route;
                    if (pr.action == "pruned" || pr.action == "diff") {
                        if (!pr.raw_paths.empty()) {
                            for (const auto& sp : pr.raw_paths) {
                                if (!sp.empty()) stub_paths.push_back(sp);
                            }
                        } else if (!pr.raw_path.empty()) {
                            stub_paths.push_back(pr.raw_path);
                        }
                    }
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
    st.stats.out_chars_total.fetch_add(out_chars_sum);

    if (pol.do_route && !rd.ran && !pol.rules_only && !user_query.empty()) {
        double rms = 0.0;
        bool rfb = false;
        rd = run_router_only(st, user_query, rms, rfb);
        ++npu_calls_sum;
        npu_ms_sum += rms;
        if (rfb) any_fallback = true;
    }

    if (rd.ran) {
        // llama-server reads the flat key "speculative.n_max" and clamps it to its own --spec-draft-n-max.
        if (!body.get("speculative.n_max") && !body.get("speculative")) {
            body.set("speculative.n_max", json::Value::make_int(rd.spec_n_max));
            modified = true;
        }
        // The key is "reasoning_budget_tokens"; "reasoning_budget" is ignored without an error.
        if (rd.reasoning_budget >= 0 && !body.get("reasoning_budget_tokens") && !body.get("thinking_budget_tokens")) {
            body.set("reasoning_budget_tokens", json::Value::make_int(rd.reasoning_budget));
            modified = true;
        }
    }

    if (debug) {
        std::string stubs_joined;
        for (size_t si = 0; si < stub_paths.size(); ++si) {
            if (si > 0) stubs_joined.push_back(',');
            stubs_joined += stub_paths[si];
        }
        dbg.emplace_back("X-NPU-Stubs", stubs_joined);
        dbg.emplace_back("X-NPU-Stubs-Count", std::to_string(stub_paths.size()));
        dbg.emplace_back("X-NPU-Calls", std::to_string(npu_calls_sum));
        dbg.emplace_back("X-NPU-Ms", std::to_string(npu_ms_sum));
        dbg.emplace_back("X-NPU-Raw-Chars", std::to_string(raw_chars_sum));
        dbg.emplace_back("X-NPU-Pruned-Chars", std::to_string(out_chars_sum));
        dbg.emplace_back("X-NPU-Span-Count", std::to_string(spans_sum));
        dbg.emplace_back("X-NPU-Kept-Count", std::to_string(kept_sum));
        dbg.emplace_back("X-NPU-Cache-Hit", any_cache_hit ? "1" : "0");
        dbg.emplace_back("X-NPU-Fallback", any_fallback ? "1" : "0");
    }

    // A watched non-streaming reply is rebuilt from the stream, which cannot carry several choices
    // or log probabilities. Leave those requests alone.
    const bool can_rebuild = body.get_number_or("n", 1.0) <= 1.0 && !body.get_bool_or("logprobs", false) &&
                             !body.get("top_logprobs") && !body.get("n_probs");
    if (pol.watch.mode != WatchMode::Off && (client_wants_stream || can_rebuild)) {
        proxy_to_llm_with_watcher(st, fd, req, body, client_wants_stream, has_tools,
                                  session_id, user_query, pol, npu_calls_sum, npu_ms_sum, dbg);
        return;
    }

    const std::string forward_body = modified ? json::dump(body) : req.body;
    proxy_to_llm_passthrough(st, fd, req, forward_body, dbg, session_id);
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
        send_simple_response(fd, 200, "OK", "application/json", "{\"status\":\"ok\",\"version\":\"v32\"}");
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
    proxy_to_llm_passthrough(*st, fd, req, req.body, {});
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --listen-host HOST            Default: 127.0.0.1\n"
              << "  --listen-port PORT            Default: 8081\n"
              << "  --allow-non-loopback          Allow binding non-loopback address\n"
              << "  --llm-host HOST               Default: 127.0.0.1\n"
              << "  --llm-port PORT               Default: 8080\n"
              << "  --llm-timeout-ms MS           Default: 1800000\n"
              << "  --npu-host HOST               Default: 127.0.0.1\n"
              << "  --npu-port PORT               Default: 52625\n"
              << "  --npu-timeout-ms MS           Default: 10000\n"
              << "  --state-dir PATH              Default: ~/.local/state/npu-gateway\n"
              << "  --retention-days N            Default: 14\n"
              << "  --default-arm A|B|C|D         Default: B (A passthrough, B rules, C v31 NPU, D stages)\n"
              << "  --default-stages LIST         e.g. t0,t1,t2,t3,t4,t5_shadow\n"
              << "  --telemetry 0|1               Default: 0; logs tool arguments and reasoning excerpts\n"
              << "  --thresholds-file PATH.json   T4 conformal threshold table\n"
              << "  --anchor-cal 0|1              T4 2-slot batch calibration (default: 0)\n"
              << "  --npu-sketch 0|1              Template pre-sketch before d1 (Arm D default: 1)\n"
              << "  --t3-pre-keep 0|1             Pre-keep top-1 T3 span before d1 (Arm D default: 1)\n"
              << "  --model TAG                   Optional model field for /v1/systemone\n"
              << "  --min-prune-chars N           Default: 600 (Arm C)\n"
              << "  --min-prune-tokens N          Default: 800 (T2)\n"
              << "  --max-npu-chars N             Default: 64000\n"
              << "  --prune-threshold F           Default: 0.15\n"
              << "  --force-keep 0|1              Default: 1 (Arm C / pre-T3)\n"
              << "  --rel-peak-topk K             Default: 2 (Arm C)\n"
              << "  --rel-peak-ratio R            Default: 1.65 (Arm C)\n"
              << "  --rel-peak-min-p F            Default: 0.05 (Arm D; Arm C forces 1e-6)\n"
              << "  --rubric en|jp                Default: en\n"
              << "  --enable-route 0|1            Default: 0\n"
              << "  --watch-mode off|shadow|active Default: off (T5)\n"
              << "  --watch-step-tokens N         Default: 256\n"
              << "  --watch-window-tokens N       Default: 1500\n"
              << "  --watch-cusum-h F             Default: 1.5\n"
              << "  --watch-cusum-drift F         Default: 0.0\n"
              << "  --watch-rubric en|jp          Default: en\n"
              << "  --watch-end-message SPEC      Default: none (none|off|auto|TEXT; active mode only)\n"
              << "  --watch-allow-tools 0|1       Default: 0\n";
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
        else if (arg == "--state-dir") cfg.state_dir = need("--state-dir");
        else if (arg == "--retention-days") cfg.retention_days = std::atoi(need("--retention-days").c_str());
        else if (arg == "--default-arm") cfg.default_arm = parse_arm_header(need("--default-arm"), Arm::A);
        else if (arg == "--default-stages") cfg.default_stages = parse_stages(need("--default-stages"));
        else if (arg == "--telemetry") cfg.default_telemetry = (need("--telemetry") != "0");
        else if (arg == "--thresholds-file") cfg.thresholds_file = need("--thresholds-file");
        else if (arg == "--anchor-cal") cfg.prune.anchor_cal = (need("--anchor-cal") != "0");
        else if (arg == "--npu-sketch") cfg.prune.npu_sketch = (need("--npu-sketch") != "0");
        else if (arg == "--t3-pre-keep") cfg.prune.t3_pre_keep = (need("--t3-pre-keep") != "0");
        else if (arg == "--model") cfg.prune.model_tag = need("--model");
        else if (arg == "--min-prune-chars") cfg.prune.min_prune_chars = static_cast<size_t>(std::strtoull(need("--min-prune-chars").c_str(), nullptr, 10));
        else if (arg == "--min-prune-tokens") cfg.prune.min_prune_tokens = static_cast<size_t>(std::strtoull(need("--min-prune-tokens").c_str(), nullptr, 10));
        else if (arg == "--max-npu-chars") cfg.prune.max_npu_chars = static_cast<size_t>(std::strtoull(need("--max-npu-chars").c_str(), nullptr, 10));
        else if (arg == "--prune-threshold") cfg.prune.threshold = std::strtod(need("--prune-threshold").c_str(), nullptr);
        else if (arg == "--force-keep") cfg.prune.force_keep = (need("--force-keep") != "0");
        else if (arg == "--rel-peak-topk") cfg.prune.rel_peak_topk = static_cast<size_t>(std::strtoull(need("--rel-peak-topk").c_str(), nullptr, 10));
        else if (arg == "--rel-peak-ratio") cfg.prune.rel_peak_ratio = std::strtod(need("--rel-peak-ratio").c_str(), nullptr);
        else if (arg == "--rel-peak-min-p") cfg.prune.rel_peak_min_p = std::strtod(need("--rel-peak-min-p").c_str(), nullptr);
        else if (arg == "--rubric") cfg.prune.rubric = need("--rubric");
        else if (arg == "--enable-route") cfg.default_route = (need("--enable-route") != "0");
        else if (arg == "--watch-mode") cfg.watch.mode = parse_watch_mode(need("--watch-mode"));
        else if (arg == "--watch-step-tokens") cfg.watch.step_tokens = static_cast<size_t>(std::strtoull(need("--watch-step-tokens").c_str(), nullptr, 10));
        else if (arg == "--watch-window-tokens") cfg.watch.window_tokens = static_cast<size_t>(std::strtoull(need("--watch-window-tokens").c_str(), nullptr, 10));
        else if (arg == "--watch-cusum-h") cfg.watch.cusum_h = std::strtod(need("--watch-cusum-h").c_str(), nullptr);
        else if (arg == "--watch-cusum-drift") cfg.watch.cusum_drift = std::strtod(need("--watch-cusum-drift").c_str(), nullptr);
        else if (arg == "--watch-rubric") cfg.watch.rubric = (to_lower_ascii(need("--watch-rubric")) == "jp") ? "jp" : "en";
        else if (arg == "--watch-end-message") cfg.watch.end_message = trim_ws(need("--watch-end-message"));
        else if (arg == "--watch-allow-tools") cfg.watch.allow_tools = (need("--watch-allow-tools") != "0");
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown arg: " << arg << "\n"; print_usage(argv[0]); return 2; }
    }

    if (!cfg.allow_non_loopback && !is_loopback_host(cfg.listen_host)) {
        std::cerr << "Refusing non-loopback bind (" << cfg.listen_host
                  << ") without --allow-non-loopback\n";
        return 2;
    }

    auto state = std::make_shared<GatewayState>(cfg);
    if (!cfg.thresholds_file.empty()) {
        std::string terr;
        if (!state->thresholds.load_file(cfg.thresholds_file, terr)) {
            std::cerr << "Failed to load thresholds file: " << terr << "\n";
            return 2;
        }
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

    std::cout << "npu_hybrid_gateway v32 listening on " << bind_ip << ":" << cfg.listen_port
              << " -> llm=" << cfg.llm_host << ":" << cfg.llm_port
              << " npu=" << cfg.npu_host << ":" << cfg.npu_port << cfg.npu_path
              << " arm=" << arm_name(cfg.default_arm)
              << " state_dir=" << cfg.state_dir
              << " watch=" << watch_mode_name(cfg.watch.mode)
              << " anchor_cal=" << (cfg.prune.anchor_cal ? 1 : 0)
              << " thresholds=" << (state->thresholds.loaded() ? cfg.thresholds_file : "default")
              << std::endl;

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
