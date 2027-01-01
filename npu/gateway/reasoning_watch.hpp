// Original C++17 NPU Hybrid Gateway component — MIT License.
// Stage T5: reads the reasoning stream, asks the NPU decision model at intervals whether the answer
// is already settled, and (in active mode) ends the reasoning through llama-server's
// /v1/chat/completions/control endpoint.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "http_client.hpp"
#include "mini_json.hpp"
#include "state_store.hpp"
#include "text_utils.hpp"

namespace qwen4::gw {

inline constexpr std::string_view kWatchRubricNoulJp =
    "この思考は、すでに最終的な答えに達していて、新しい疑問を挙げずに同じ確認を繰り返している。";

inline constexpr std::string_view kWatchRubricNoulEn =
    "Has this chain-of-thought already reached a final concrete answer and is now only repeating verification/re-checks without exploring any new question or fixing an error?";

inline constexpr std::string_view kWatchEndMessageJa =
    "思考の上限に近づきました。追加の再確認をやめ、これまでの整理から最終回答を出力してください。";

inline constexpr std::string_view kWatchEndMessageEn =
    "Approaching the reasoning limit. Stop re-checking and write your final answer directly from what you already have.";

inline std::string resolve_watch_end_message(std::string_view spec, std::string_view user_query) {
    const std::string trimmed = trim_ws(spec);
    const std::string low = to_lower_ascii(trimmed);
    if (low.empty() || low == "none" || low == "off") return {};
    if (low == "auto") {
        return (classify_language(user_query) == "ja")
                   ? std::string(kWatchEndMessageJa)
                   : std::string(kWatchEndMessageEn);
    }
    return trimmed;
}

enum class WatchMode { Off, Shadow, Active };

inline std::string watch_mode_name(WatchMode m) {
    switch (m) {
        case WatchMode::Off: return "off";
        case WatchMode::Shadow: return "shadow";
        case WatchMode::Active: return "active";
    }
    return "off";
}

inline WatchMode parse_watch_mode(std::string_view sv) {
    const std::string l = to_lower_ascii(trim_ws(sv));
    if (l == "shadow" || l == "1" || l == "log") return WatchMode::Shadow;
    if (l == "active" || l == "on" || l == "2") return WatchMode::Active;
    return WatchMode::Off;
}

struct WatchConfig {
    WatchMode mode = WatchMode::Off;
    size_t step_tokens = 256;
    size_t window_tokens = 1500;
    double cusum_h = 1.5;      // trigger level, chosen on d1:2b
    double cusum_drift = 0.0;  // S = max(0, S + logit(p) - drift)
    std::string rubric = "en"; // "en" separated looping from working far better than "jp" on d1:2b
    std::string end_message = "none"; // "none"|"off"|""|"auto"|custom text (injected only in active mode)
    bool allow_tools = false;
};

struct WatchStepRecord {
    size_t tokens = 0;
    double p = 0.0;
    double s = 0.0;
    double npu_ms = 0.0;
    std::string tail_preview;
    std::string error;
};

struct WatchSummary {
    WatchMode mode = WatchMode::Off;
    std::string completion_id;
    bool has_tools = false;
    bool tools_suppressed = false;
    size_t total_reasoning_tokens = 0;
    size_t checks = 0;
    double max_s = 0.0;
    bool triggered = false;
    size_t trigger_tokens = 0;
    std::string trigger_tail;
    bool control_sent = false;
    bool control_skipped_ended = false;
    bool has_ufffd = false;
    size_t npu_calls = 0;
    double npu_ms = 0.0;
    size_t skipped_npu_busy = 0;
    int control_status = 0;
    std::string control_response;
    std::vector<WatchStepRecord> steps;
};

inline std::string build_watch_systemone_payload(std::string_view user_query,
                                                 std::string_view reasoning_tail,
                                                 const std::string& model_tag,
                                                 std::string_view rubric = "en") {
    namespace json = qwen4::npu::json;
    const bool use_jp = (to_lower_ascii(trim_ws(rubric)) == "jp");
    json::Value q = json::Value::make_object();
    q.set("type", json::Value::make_string("noul"));
    if (use_jp) {
        q.set("instructions", json::Value::make_string(std::string(kWatchRubricNoulJp)));
        json::Value crit = json::Value::make_object();
        crit.set("true", json::Value::make_string("すでに最終的な答えが出ており、新しい論点や疑問がなく同じ確認を繰り返している"));
        crit.set("false", json::Value::make_string("まだ分析や検証が進行中で、新しい論点・疑問・手順を検討している"));
        q.set("criteria", std::move(crit));
    } else {
        q.set("instructions", json::Value::make_string(std::string(kWatchRubricNoulEn)));
        json::Value crit = json::Value::make_object();
        crit.set("true", json::Value::make_string("The thinking already stated a concrete final answer and is now looping or redundantly re-checking the exact same steps without any new doubt"));
        crit.set("false", json::Value::make_string("The thinking is still working toward the answer, computing new steps, or actively investigating a genuine discrepancy or alternative"));
        q.set("criteria", std::move(crit));
    }

    json::Value questions = json::Value::make_object();
    questions.set("repeat_check", std::move(q));

    std::string state;
    if (!user_query.empty()) {
        state += "USER QUESTION:\n" + utf8_truncate_bytes(user_query, 600) + "\n\n";
    }
    state += "REASONING TRACE:\n";
    state += std::string(reasoning_tail);

    json::Value body = json::Value::make_object();
    body.set("state", json::Value::make_string(std::move(state)));
    body.set("questions", std::move(questions));
    if (!model_tag.empty()) {
        body.set("model", json::Value::make_string(model_tag));
    }
    return json::dump(body);
}

// Asynchronous 1-in-flight watcher per completion request.
class ReasoningWatcher {
public:
    ReasoningWatcher(WatchConfig wcfg,
                     std::string session_id,
                     std::string user_query,
                     bool has_tools,
                     std::string llm_host, int llm_port,
                     std::string npu_host, int npu_port, std::string npu_path, int npu_timeout_ms,
                     std::string model_tag,
                     std::atomic<bool>* global_npu_busy = nullptr)
        : wcfg_(wcfg),
          session_id_(std::move(session_id)),
          user_query_(std::move(user_query)),
          has_tools_(has_tools),
          llm_host_(std::move(llm_host)),
          llm_port_(llm_port),
          npu_host_(std::move(npu_host)),
          npu_port_(npu_port),
          npu_path_(std::move(npu_path)),
          npu_timeout_ms_(npu_timeout_ms),
          model_tag_(std::move(model_tag)),
          global_npu_busy_(global_npu_busy) {
        summary_.mode = wcfg_.mode;
        summary_.has_tools = has_tools_;
        summary_.tools_suppressed = (wcfg_.mode == WatchMode::Active && has_tools_ && !wcfg_.allow_tools);
        if (wcfg_.mode != WatchMode::Off) {
            worker_ = std::thread([this]() { run_loop(); });
        }
    }

    ~ReasoningWatcher() {
        stop_and_join();
    }

    void set_completion_id(const std::string& cid) {
        if (cid.empty()) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (summary_.completion_id.empty()) {
            summary_.completion_id = cid;
        }
    }

    // Called on the SSE relay hot path: NEVER blocks on NPU I/O!
    void on_reasoning_delta(std::string_view delta, size_t total_est_tokens, std::string_view full_reasoning) {
        if (wcfg_.mode == WatchMode::Off || delta.empty()) return;
        std::lock_guard<std::mutex> lock(mu_);
        in_reasoning_ = true;
        summary_.total_reasoning_tokens = total_est_tokens;
        if (summary_.triggered) return;
        if (pending_ || in_flight_) return;
        if (total_est_tokens < last_check_tokens_ + wcfg_.step_tokens) return;

        last_check_tokens_ = total_est_tokens;
        pending_tokens_ = total_est_tokens;
        pending_tail_ = utf8_suffix_est_tokens(full_reasoning, wcfg_.window_tokens);
        pending_ = true;
        cv_.notify_one();
    }

    void on_reasoning_ended() {
        std::lock_guard<std::mutex> lock(mu_);
        in_reasoning_ = false;
        reasoning_closed_ = true;
    }

    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            cv_.notify_all();
        }
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    WatchSummary summary() const {
        std::lock_guard<std::mutex> lock(mu_);
        return summary_;
    }

    void set_has_ufffd(bool v) {
        std::lock_guard<std::mutex> lock(mu_);
        summary_.has_ufffd = v;
    }

    void set_total_tokens(size_t total_est_tokens) {
        std::lock_guard<std::mutex> lock(mu_);
        summary_.total_reasoning_tokens = total_est_tokens;
    }

    qwen4::npu::json::Value to_log_json() const {
        namespace json = qwen4::npu::json;
        WatchSummary s = summary();
        json::Value o = json::Value::make_object();
        o.set("ts", json::Value::make_string(now_iso8601_utc()));
        o.set("session_id", json::Value::make_string(session_id_));
        o.set("mode", json::Value::make_string(watch_mode_name(s.mode)));
        o.set("completion_id", json::Value::make_string(s.completion_id));
        o.set("has_tools", json::Value::make_bool(s.has_tools));
        o.set("tools_suppressed", json::Value::make_bool(s.tools_suppressed));
        o.set("total_reasoning_tokens", json::Value::make_int(static_cast<int64_t>(s.total_reasoning_tokens)));
        o.set("checks", json::Value::make_int(static_cast<int64_t>(s.checks)));
        o.set("cusum_h", json::Value::make_number(wcfg_.cusum_h));
        o.set("cusum_drift", json::Value::make_number(wcfg_.cusum_drift));
        o.set("watch_rubric", json::Value::make_string(wcfg_.rubric));
        o.set("step_tokens", json::Value::make_int(static_cast<int64_t>(wcfg_.step_tokens)));
        o.set("max_s", json::Value::make_number(s.max_s));
        o.set("triggered", json::Value::make_bool(s.triggered));
        o.set("trigger_tokens", json::Value::make_int(static_cast<int64_t>(s.trigger_tokens)));
        o.set("trigger_tail", json::Value::make_string(s.trigger_tail));
        o.set("control_sent", json::Value::make_bool(s.control_sent));
        o.set("control_skipped_ended", json::Value::make_bool(s.control_skipped_ended));
        o.set("has_ufffd", json::Value::make_bool(s.has_ufffd));
        o.set("npu_calls", json::Value::make_int(static_cast<int64_t>(s.npu_calls)));
        o.set("npu_ms", json::Value::make_number(s.npu_ms));
        o.set("skipped_npu_busy", json::Value::make_int(static_cast<int64_t>(s.skipped_npu_busy)));
        o.set("control_status", json::Value::make_int(s.control_status));
        if (!s.control_response.empty()) {
            o.set("control_response", json::Value::make_string(s.control_response));
        }

        json::Value p_arr = json::Value::make_array();
        json::Value s_arr = json::Value::make_array();
        json::Value step_arr = json::Value::make_array();
        for (const auto& st : s.steps) {
            p_arr.arr_val.push_back(json::Value::make_number(st.p));
            s_arr.arr_val.push_back(json::Value::make_number(st.s));
            json::Value sv = json::Value::make_object();
            sv.set("tokens", json::Value::make_int(static_cast<int64_t>(st.tokens)));
            sv.set("p", json::Value::make_number(st.p));
            sv.set("s", json::Value::make_number(st.s));
            sv.set("npu_ms", json::Value::make_number(st.npu_ms));
            if (!st.error.empty()) sv.set("error", json::Value::make_string(st.error));
            step_arr.arr_val.push_back(std::move(sv));
        }
        o.set("p_series", std::move(p_arr));
        o.set("s_series", std::move(s_arr));
        o.set("steps", std::move(step_arr));
        return o;
    }

private:
    void run_loop() {
        namespace http = qwen4::npu::http;
        namespace json = qwen4::npu::json;

        double cusum_s = 0.0;
        while (true) {
            size_t snap_tokens = 0;
            std::string snap_tail;
            std::string cid;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this]() { return pending_ || stop_; });
                if (!pending_ && stop_) break;
                snap_tokens = pending_tokens_;
                snap_tail = std::move(pending_tail_);
                cid = summary_.completion_id;
                pending_ = false;
                in_flight_ = true;
            }

            // Process-wide NPU mutual exclusion: skip watcher check if another NPU call is active.
            bool acquired = false;
            if (global_npu_busy_) {
                bool expected = false;
                if (!global_npu_busy_->compare_exchange_strong(expected, true)) {
                    std::lock_guard<std::mutex> lock(mu_);
                    ++summary_.skipped_npu_busy;
                    in_flight_ = false;
                    continue;
                }
                acquired = true;
            }

            const std::string payload = build_watch_systemone_payload(user_query_, snap_tail, model_tag_, wcfg_.rubric);
            const auto t0 = std::chrono::steady_clock::now();
            const http::Response npu_resp = http::post_json(
                npu_host_, npu_port_, npu_path_, payload, npu_timeout_ms_);
            const auto t1 = std::chrono::steady_clock::now();
            if (acquired) global_npu_busy_->store(false);
            const double npu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            WatchStepRecord rec;
            rec.tokens = snap_tokens;
            rec.npu_ms = npu_ms;
            rec.tail_preview = utf8_suffix_codepoints(snap_tail, 200);

            bool valid = false;
            if (!npu_resp.ok() || npu_resp.status != 200) {
                rec.error = !npu_resp.error.empty() ? npu_resp.error : ("HTTP " + std::to_string(npu_resp.status));
            } else {
                json::Value parsed;
                std::string perr;
                if (!json::parse(npu_resp.body, parsed, perr) || !parsed.is_object()) {
                    rec.error = "invalid JSON: " + perr;
                } else if (const auto* answers = parsed.get("answers"); answers && answers->is_object()) {
                    if (const auto* rc = answers->get("repeat_check"); rc && rc->is_object()) {
                        rec.p = clamp_prob(rc->get_number_or("noul", 0.0));
                        valid = true;
                    } else {
                        rec.error = "missing repeat_check";
                    }
                } else {
                    rec.error = "missing answers";
                }
            }

            bool should_fire_control = false;
            std::string fire_cid;
            if (valid) {
                const double l = logit(rec.p);
                cusum_s = std::max(0.0, cusum_s + l - wcfg_.cusum_drift);
                rec.s = cusum_s;
            } else {
                rec.s = cusum_s;
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                ++summary_.checks;
                ++summary_.npu_calls;
                summary_.npu_ms += npu_ms;
                if (rec.s > summary_.max_s) summary_.max_s = rec.s;
                if (valid && !summary_.triggered && cusum_s >= wcfg_.cusum_h) {
                    summary_.triggered = true;
                    summary_.trigger_tokens = snap_tokens;
                    summary_.trigger_tail = rec.tail_preview;
                    if (wcfg_.mode == WatchMode::Active && !summary_.tools_suppressed) {
                        fire_cid = summary_.completion_id.empty() ? cid : summary_.completion_id;
                        if (reasoning_closed_ || !in_reasoning_) {
                            summary_.control_skipped_ended = true;
                        } else if (!fire_cid.empty() && !summary_.control_sent) {
                            should_fire_control = true;
                            summary_.control_sent = true;
                        }
                    }
                }
                summary_.steps.push_back(std::move(rec));
                in_flight_ = false;
            }

            if (should_fire_control) {
                json::Value ctrl = json::Value::make_object();
                ctrl.set("id", json::Value::make_string(fire_cid));
                ctrl.set("action", json::Value::make_string("reasoning_end"));
                const http::Response ctrl_resp = http::post_json(
                    llm_host_, llm_port_, "/v1/chat/completions/control", json::dump(ctrl), 2000);
                std::lock_guard<std::mutex> lock(mu_);
                summary_.control_status = ctrl_resp.status;
                summary_.control_response = ctrl_resp.error.empty() ? ctrl_resp.body : ctrl_resp.error;
            }
        }
    }

    WatchConfig wcfg_;
    std::string session_id_;
    std::string user_query_;
    bool has_tools_ = false;
    std::string llm_host_;
    int llm_port_ = 8080;
    std::string npu_host_;
    int npu_port_ = 52625;
    std::string npu_path_;
    int npu_timeout_ms_ = 10000;
    std::string model_tag_;
    std::atomic<bool>* global_npu_busy_ = nullptr;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
    bool stop_ = false;
    bool pending_ = false;
    bool in_flight_ = false;
    bool in_reasoning_ = false;
    bool reasoning_closed_ = false;
    size_t last_check_tokens_ = 0;
    size_t pending_tokens_ = 0;
    std::string pending_tail_;
    WatchSummary summary_;
};

// Incremental HTTP Transfer-Encoding: chunked decoder for live SSE streaming.
class IncrementalChunkDecoder {
public:
    void feed(std::string_view bytes, std::string& out_decoded) {
        buf_.append(bytes);
        while (true) {
            if (done_) break;
            if (need_crlf_after_chunk_) {
                if (buf_.size() < 2) break;
                if (buf_[0] == '\r' && buf_[1] == '\n') buf_.erase(0, 2);
                else if (buf_[0] == '\n') buf_.erase(0, 1);
                need_crlf_after_chunk_ = false;
            }
            if (chunk_remaining_ == 0) {
                const size_t eol = buf_.find("\r\n");
                if (eol == std::string::npos) break;
                std::string size_line = buf_.substr(0, eol);
                buf_.erase(0, eol + 2);
                const size_t semi = size_line.find(';');
                if (semi != std::string::npos) size_line.resize(semi);
                size_line = trim_ws(size_line);
                if (size_line.empty()) continue;
                size_t len = 0;
                try {
                    size_t idx = 0;
                    len = std::stoull(size_line, &idx, 16);
                    if (idx != size_line.size()) { done_ = true; break; }
                } catch (...) {
                    done_ = true;
                    break;
                }
                if (len == 0) {
                    done_ = true;
                    break;
                }
                chunk_remaining_ = len;
            }
            const size_t take = std::min(chunk_remaining_, buf_.size());
            if (take == 0) break;
            out_decoded.append(buf_.data(), take);
            buf_.erase(0, take);
            chunk_remaining_ -= take;
            if (chunk_remaining_ == 0) {
                need_crlf_after_chunk_ = true;
            }
        }
    }

    bool done() const { return done_; }

private:
    std::string buf_;
    size_t chunk_remaining_ = 0;
    bool need_crlf_after_chunk_ = false;
    bool done_ = false;
};

// Reassembles SSE chat.completion.chunk events into an OpenAI non-streaming chat.completion JSON
// and tracks completion_id / reasoning_content / content deltas live.
class SseChatAccumulator {
public:
    void feed(std::string_view sse_bytes,
              std::string& out_new_reasoning_delta,
              bool& out_reasoning_ended) {
        out_new_reasoning_delta.clear();
        out_reasoning_ended = false;
        buf_.append(sse_bytes);
        while (true) {
            const size_t nl = buf_.find('\n');
            if (nl == std::string::npos) break;
            std::string line = buf_.substr(0, nl);
            buf_.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) != 0) continue;
            std::string payload = trim_ws(line.substr(5));
            if (payload.empty()) continue;
            if (payload == "[DONE]") {
                saw_done_ = true;
                out_reasoning_ended = true;
                continue;
            }
            process_event(payload, out_new_reasoning_delta, out_reasoning_ended);
        }
    }

    const std::string& completion_id() const { return id_; }
    const std::string& reasoning_content() const { return reasoning_; }
    size_t reasoning_chunks() const { return reasoning_chunks_; }
    const std::string& content() const { return content_; }
    bool saw_done() const { return saw_done_; }
    const std::string& error_json() const { return error_json_; }

    std::string to_completion_json() const {
        namespace json = qwen4::npu::json;
        json::Value root = json::Value::make_object();
        root.set("id", json::Value::make_string(id_));
        root.set("object", json::Value::make_string("chat.completion"));
        root.set("created", json::Value::make_int(created_));
        root.set("model", json::Value::make_string(model_));
        if (!system_fingerprint_.empty()) {
            root.set("system_fingerprint", json::Value::make_string(system_fingerprint_));
        }

        json::Value msg = json::Value::make_object();
        msg.set("role", json::Value::make_string(role_.empty() ? "assistant" : role_));
        if (!content_.empty() || tool_calls_.empty()) {
            msg.set("content", json::Value::make_string(content_));
        } else {
            msg.set("content", json::Value::make_null());
        }
        if (!reasoning_.empty()) {
            msg.set("reasoning_content", json::Value::make_string(reasoning_));
        }
        if (!tool_calls_.empty()) {
            json::Value tcs = json::Value::make_array();
            for (const auto& tc : tool_calls_) {
                json::Value item = json::Value::make_object();
                item.set("id", json::Value::make_string(tc.id));
                item.set("type", json::Value::make_string(tc.type.empty() ? "function" : tc.type));
                json::Value fn = json::Value::make_object();
                fn.set("name", json::Value::make_string(tc.name));
                fn.set("arguments", json::Value::make_string(tc.arguments));
                item.set("function", std::move(fn));
                tcs.arr_val.push_back(std::move(item));
            }
            msg.set("tool_calls", std::move(tcs));
        }

        json::Value choice = json::Value::make_object();
        choice.set("index", json::Value::make_int(0));
        choice.set("message", std::move(msg));
        if (!finish_reason_.empty()) {
            choice.set("finish_reason", json::Value::make_string(finish_reason_));
        } else {
            choice.set("finish_reason", json::Value::make_null());
        }
        json::Value choices = json::Value::make_array();
        choices.arr_val.push_back(std::move(choice));
        root.set("choices", std::move(choices));

        if (has_usage_) root.set("usage", usage_);
        if (has_timings_) root.set("timings", timings_);
        return json::dump(root);
    }

private:
    struct ToolCallAcc {
        std::string id;
        std::string type;
        std::string name;
        std::string arguments;
    };

    void process_event(const std::string& payload, std::string& out_rdelta, bool& out_reasoning_ended) {
        namespace json = qwen4::npu::json;
        json::Value ev;
        std::string err;
        if (!json::parse(payload, ev, err) || !ev.is_object()) return;

        if (ev.get("error")) {
            error_json_ = payload;
            return;
        }
        if (id_.empty()) id_ = ev.get_string_or("id");
        if (model_.empty()) model_ = ev.get_string_or("model");
        if (created_ == 0) {
            if (const auto* cv = ev.get("created"); cv && cv->is_number()) {
                created_ = static_cast<int64_t>(cv->num_val);
            }
        }
        if (system_fingerprint_.empty()) {
            system_fingerprint_ = ev.get_string_or("system_fingerprint");
        }
        if (const auto* uv = ev.get("usage"); uv && uv->is_object()) {
            usage_ = *uv;
            has_usage_ = true;
        }
        if (const auto* tv = ev.get("timings"); tv && tv->is_object()) {
            timings_ = *tv;
            has_timings_ = true;
        }

        const auto* choices = ev.get("choices");
        if (!choices || !choices->is_array() || choices->arr_val.empty()) return;
        const auto& c0 = choices->arr_val[0];
        if (!c0.is_object()) return;

        if (const auto* fr = c0.get("finish_reason"); fr && fr->is_string() && !fr->str_val.empty()) {
            finish_reason_ = fr->str_val;
            out_reasoning_ended = true;
        }
        const auto* delta = c0.get("delta");
        if (!delta || !delta->is_object()) return;
        if (const auto* rv = delta->get("role"); rv && rv->is_string() && !rv->str_val.empty()) {
            role_ = rv->str_val;
        }
        if (const auto* rc = delta->get("reasoning_content"); rc && rc->is_string() && !rc->str_val.empty()) {
            reasoning_ += rc->str_val;
            ++reasoning_chunks_;
            out_rdelta += rc->str_val;
        }
        if (const auto* ct = delta->get("content"); ct && ct->is_string() && !ct->str_val.empty()) {
            content_ += ct->str_val;
            out_reasoning_ended = true;
        }
        if (const auto* tcs = delta->get("tool_calls"); tcs && tcs->is_array()) {
            if (!tcs->arr_val.empty()) out_reasoning_ended = true;
            for (const auto& tci : tcs->arr_val) {
                if (!tci.is_object()) continue;
                const size_t idx = static_cast<size_t>(std::max(0.0, tci.get_number_or("index", 0.0)));
                if (idx >= tool_calls_.size()) tool_calls_.resize(idx + 1);
                auto& acc = tool_calls_[idx];
                if (const auto* s = tci.get("id"); s && s->is_string() && !s->str_val.empty()) acc.id = s->str_val;
                if (const auto* s = tci.get("type"); s && s->is_string() && !s->str_val.empty()) acc.type = s->str_val;
                if (const auto* fn = tci.get("function"); fn && fn->is_object()) {
                    if (const auto* s = fn->get("name"); s && s->is_string()) acc.name += s->str_val;
                    if (const auto* s = fn->get("arguments"); s && s->is_string()) acc.arguments += s->str_val;
                }
            }
        }
    }

    std::string buf_;
    std::string id_;
    std::string model_;
    std::string system_fingerprint_;
    int64_t created_ = 0;
    std::string role_;
    std::string reasoning_;
    size_t reasoning_chunks_ = 0;
    std::string content_;
    std::string finish_reason_;
    std::vector<ToolCallAcc> tool_calls_;
    bool has_usage_ = false;
    qwen4::npu::json::Value usage_;
    bool has_timings_ = false;
    qwen4::npu::json::Value timings_;
    bool saw_done_ = false;
    std::string error_json_;
};

} // namespace qwen4::gw
