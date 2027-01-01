// Original C++17 NPU Hybrid Gateway component — MIT License.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mini_json.hpp"
#include "sha256.hpp"

namespace qwen4::npu {

struct Span {
    size_t index = 0;       // 0-based index among ALL spans
    size_t start_line = 0;  // 0-based inclusive
    size_t end_line = 0;    // 0-based exclusive
    std::string text;
    bool force_keep = false;
    std::string force_reason;
    bool is_outlier = false; // structural rarity flag (template-frequency segmentation)
};

struct PruneConfig {
    size_t min_prune_chars = 600;       // short-output bypass (0 ms overhead)
    size_t max_npu_chars = 64000;       // cap to stay well below d1 32K-tok limit
    size_t header_keep_lines = 5;       // always keep first N lines
    size_t tail_keep_lines = 20;        // always keep last N lines
    size_t max_uncertain_spans = 16;    // d1:3b/d1:2b set_size=16 (use 14 when piggybacking router heads!)
    double threshold = 0.20;            // conservative recall-first threshold (tune via ROC!)
    bool template_segment = true;       // isolate rare line-templates from repetitive bulk (general, zero keywords)
    bool force_keep = true;             // keyword force-keep (false = pure NPU-only ablation, header/tail still kept)
    size_t rel_peak_topk = 0;           // contrast-gated relative peak rescue: top-K uncertain spans (0 = OFF)
    double rel_peak_ratio = 1.8;        // rescue only when p >= rel_peak_ratio * median_p (ignores flat noise!)
    std::string rubric = "en";          // "en" (recommended for d1 JP calibration) or "jp"
    std::string model_tag;              // optional "model" field for /v1/systemone
};

struct RouteDecision {
    bool ran = false;
    std::string effort = "normal";      // lookup | normal | deep
    std::string domain = "mixed";       // jp_prose | code_json | mixed
    int spec_n_max = 2;                 // 1 (jp_prose), 2 (mixed), 3 (code_json)
    int reasoning_budget = -1;          // -1 = leave caller default
    bool jp_guard = true;
};

struct SpanScore {
    size_t index = 0;
    size_t start_line = 0;
    size_t end_line = 0;
    bool force_keep = false;
    std::string force_reason;
    double noul = 1.0;
    bool kept = true;
};

struct PruneResult {
    std::string text;
    size_t raw_chars = 0;
    size_t pruned_chars = 0;
    size_t span_count = 0;
    size_t uncertain_count = 0;
    size_t kept_count = 0;
    bool bypassed = false;
    bool cache_hit = false;
    bool fallback = false;
    double npu_ms = 0.0;
    RouteDecision route;
    std::vector<SpanScore> span_scores;
    std::string error;
};

// Pure distribution-based contrast-gated relative-peak rescue (zero keywords!).
inline size_t apply_contrast_relative_peak(const std::vector<size_t>& uncertain_indices,
                                           const std::unordered_map<size_t, double>& uncertain_prob,
                                           size_t top_k, double ratio, std::vector<bool>& keep) {
    if (top_k == 0 || ratio <= 0.0 || uncertain_indices.empty()) return 0;
    std::vector<std::pair<double, size_t>> ranked;
    std::vector<double> vals;
    ranked.reserve(uncertain_indices.size());
    vals.reserve(uncertain_indices.size());
    for (size_t idx : uncertain_indices) {
        auto it = uncertain_prob.find(idx);
        const double p = (it != uncertain_prob.end()) ? it->second : 1.0;
        ranked.emplace_back(p, idx);
        vals.push_back(p);
    }
    std::sort(vals.begin(), vals.end());
    const size_t m = vals.size();
    const double median_p = (m % 2 == 1) ? vals[m / 2] : (0.5 * (vals[m / 2 - 1] + vals[m / 2]));
    if (median_p < 0.0) return 0;
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    const double floor_p = std::max(1e-6, ratio * median_p);
    const size_t limit = std::min(top_k, ranked.size());
    size_t rescued = 0;
    for (size_t r = 0; r < limit; ++r) {
        if (ranked[r].first >= floor_p && ranked[r].second < keep.size() && !keep[ranked[r].second]) {
            keep[ranked[r].second] = true;
            ++rescued;
        }
    }
    return rescued;
}

// Marker emitted for dropped runs (also prevents double-pruning an already pruned message).
inline constexpr std::string_view kPrunedMarkerPrefix = "[... pruned ";
inline constexpr std::string_view kPrunedMarkerSuffix = " by NPU d1 ...]";

inline std::vector<std::string> split_lines_preserve(std::string_view text) {
    std::vector<std::string> lines;
    if (text.empty()) return lines;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string_view::npos) {
            lines.emplace_back(text.substr(pos));
            break;
        }
        lines.emplace_back(text.substr(pos, nl - pos + 1));
        pos = nl + 1;
    }
    return lines;
}

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline std::string utf8_truncate(std::string_view sv, size_t max_bytes) {
    if (sv.size() <= max_bytes) return std::string(sv);
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(sv[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(sv.substr(0, cut));
}

inline std::string utf8_suffix(std::string_view sv, size_t max_bytes) {
    if (sv.size() <= max_bytes) return std::string(sv);
    size_t start = sv.size() - max_bytes;
    while (start < sv.size() && (static_cast<unsigned char>(sv[start]) & 0xC0u) == 0x80u) {
        ++start;
    }
    return std::string(sv.substr(start));
}

// Deterministic high-recall force-keep rules BEFORE asking NPU d1.
// Returns non-empty reason string when the span MUST be kept.
inline std::string check_force_keep(std::string_view text) {
    // High-signal ASCII patterns (case-insensitive via lowered copy).
    // Strictly universal diagnostic/JSON fatal markers (no warn floods, no benchmark-specific words).
    const std::string lower = to_lower_ascii(text);
    static constexpr std::array<std::string_view, 32> kAsciiFatal = {
        "error:", "error ", "[error]", "\"error\"", "\"fatal\"", "\"critical\"",
        "\"level\":\"error\"", "\"level\": \"error\"",
        "\"level\":\"fatal\"", "\"level\": \"fatal\"",
        "\"level\":\"critical\"", "\"level\": \"critical\"",
        "\"severity\":\"error\"", "\"severity\": \"error\"",
        "\"severity\":\"critical\"", "\"severity\": \"critical\"",
        "fatal:", "panic:", "traceback",
        "exception", "failed", "failure", "assertion", "assert ",
        "segmentation fault", "sigsegv", "undefined reference",
        " oom ", "oom-killer", "oomkilled", "oom:",
        "out of memory"
    };
    for (const auto kw : kAsciiFatal) {
        if (lower.find(kw) != std::string::npos) return std::string("kw:") + std::string(kw);
    }
    if (lower.find("syntaxerror") != std::string::npos) return "kw:syntaxerror";
    if (lower.find("typeerror") != std::string::npos) return "kw:typeerror";
    if (lower.find("diff --git") != std::string::npos) return "kw:diff --git";
    if (lower.find("\n@@") != std::string::npos || text.rfind("@@", 0) == 0) return "kw:@@";

    // High-signal Japanese diagnostic terms (UTF-8 exact match).
    static constexpr std::array<std::string_view, 8> kJaFatal = {
        "エラー", "失敗", "例外", "警告", "不一致", "未定義", "中断", "異常"
    };
    for (const auto kw : kJaFatal) {
        if (text.find(kw) != std::string_view::npos) return std::string("ja:") + std::string(kw);
    }
    return {};
}

// Normalize a line to its structural template signature by collapsing variable
// digits and long hex runs into single placeholders (general, language-agnostic,
// zero hardcoded domain keywords!).
inline std::string normalize_line_template(std::string_view line) {
    std::string out;
    out.reserve(line.size());
    bool in_num = false;
    size_t i = 0;
    while (i < line.size()) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        // Collapse 0x... hex literals.
        if (c == '0' && i + 2 < line.size() && (line[i + 1] == 'x' || line[i + 1] == 'X')) {
            size_t j = i + 2;
            while (j < line.size() && std::isxdigit(static_cast<unsigned char>(line[j]))) ++j;
            if (j > i + 2) {
                if (!in_num) out.push_back('#');
                in_num = true;
                i = j;
                continue;
            }
        }
        if (c >= '0' && c <= '9') {
            if (!in_num) out.push_back('#');
            in_num = true;
            ++i;
            continue;
        }
        // Collapse long lowercase/uppercase hex tokens (>=6 chars containing both or >=8 hex).
        if (std::isxdigit(c)) {
            size_t j = i;
            bool has_digit = false;
            while (j < line.size() && std::isxdigit(static_cast<unsigned char>(line[j]))) {
                if (line[j] >= '0' && line[j] <= '9') has_digit = true;
                ++j;
            }
            const size_t hlen = j - i;
            if (hlen >= 6 && has_digit && (j == line.size() || !std::isalnum(static_cast<unsigned char>(line[j])))) {
                if (!in_num) out.push_back('#');
                in_num = true;
                i = j;
                continue;
            }
        }
        in_num = false;
        out.push_back(static_cast<char>(c));
        ++i;
    }
    // Trim trailing CR/LF so last line matches.
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
}

// Split raw tool output into contiguous line-aligned spans:
//   - Header (first header_keep_lines lines): always force_keep
//   - Tail (last tail_keep_lines lines): always force_keep
//   - Middle: when repetitive bulk is detected (skel_freq >= 3 on >= 40% of lines),
//     isolate rare outlier lines into dedicated spans so they are NOT diluted by
//     10-15 routine noise lines during NPU d1 scoring! Otherwise balanced line blocks.
inline std::vector<Span> split_into_spans(std::string_view raw, const PruneConfig& cfg) {
    const auto lines = split_lines_preserve(raw);
    std::vector<Span> spans;
    if (lines.empty()) return spans;

    const size_t n = lines.size();
    const size_t hdr_end = std::min(n, cfg.header_keep_lines);
    const size_t tail_start = (n > cfg.tail_keep_lines) ? std::max(hdr_end, n - cfg.tail_keep_lines) : hdr_end;

    auto concat_lines = [&](size_t a, size_t b) {
        std::string s;
        for (size_t i = a; i < b; ++i) s += lines[i];
        return s;
    };

    if (hdr_end > 0) {
        spans.push_back(Span{spans.size(), 0, hdr_end, concat_lines(0, hdr_end), true, "header", false});
    }

    if (tail_start > hdr_end) {
        const size_t mid_lines = tail_start - hdr_end;
        const size_t max_blocks = std::max<size_t>(1, cfg.max_uncertain_spans);

        bool used_template = false;
        if (cfg.template_segment && mid_lines >= 12 && max_blocks >= 3) {
            std::unordered_map<std::string, size_t> freq;
            freq.reserve(mid_lines);
            std::vector<std::string> skels;
            skels.reserve(mid_lines);
            for (size_t i = hdr_end; i < tail_start; ++i) {
                std::string sk = normalize_line_template(lines[i]);
                ++freq[sk];
                skels.push_back(std::move(sk));
            }
            size_t rep_count = 0;
            std::vector<bool> is_rare(mid_lines, false);
            for (size_t j = 0; j < mid_lines; ++j) {
                if (freq[skels[j]] >= 3) {
                    ++rep_count;
                } else {
                    is_rare[j] = true;
                }
            }
            // Activate only when genuine repetitive bulk exists (>=40% repetitive lines AND at least 1 outlier).
            const bool has_rare = (rep_count < mid_lines);
            if (has_rare && rep_count * 10 >= mid_lines * 4) {
                // Expand each rare line by +-1 neighbor context line so multi-line errors and
                // section/TOML headers stay attached to 1-line needles!
                std::vector<bool> expanded(mid_lines, false);
                for (size_t j = 0; j < mid_lines; ++j) {
                    if (is_rare[j]) {
                        if (j > 0) expanded[j - 1] = true;
                        expanded[j] = true;
                        if (j + 1 < mid_lines) expanded[j + 1] = true;
                    }
                }

                struct Run { size_t a; size_t b; bool rare; };
                auto build_runs = [&](const std::vector<bool>& mask) {
                    std::vector<Run> rs;
                    size_t j = 0;
                    while (j < mid_lines) {
                        const bool r = mask[j];
                        size_t k = j + 1;
                        while (k < mid_lines && mask[k] == r) ++k;
                        rs.push_back(Run{hdr_end + j, hdr_end + k, r});
                        j = k;
                    }
                    return rs;
                };

                std::vector<Run> runs = build_runs(expanded);

                // If runs > max_blocks, coalesce short bulk bridges (<=3 lines) between nearby rare runs.
                if (runs.size() > max_blocks) {
                    for (size_t ri = 1; ri + 1 < runs.size(); ++ri) {
                        if (!runs[ri].rare && (runs[ri].b - runs[ri].a) <= 3 &&
                            runs[ri - 1].rare && runs[ri + 1].rare) {
                            for (size_t p = runs[ri].a - hdr_end; p < runs[ri].b - hdr_end; ++p) {
                                expanded[p] = true;
                            }
                        }
                    }
                    runs = build_runs(expanded);
                }

                // Subdivide large bulk runs across remaining slot budget up to max_blocks so
                // 60-80 bulk lines don't collapse into 1 giant span hiding numeric-only anomalies!
                if (runs.size() <= max_blocks) {
                    while (runs.size() < max_blocks) {
                        size_t best_idx = runs.size();
                        size_t best_len = 0;
                        for (size_t ri = 0; ri < runs.size(); ++ri) {
                            const size_t len = runs[ri].b - runs[ri].a;
                            if (!runs[ri].rare && len >= 2 && len > best_len) {
                                best_len = len;
                                best_idx = ri;
                            }
                        }
                        if (best_idx == runs.size()) break;
                        const Run orig = runs[best_idx];
                        const size_t mid = orig.a + (orig.b - orig.a) / 2;
                        runs[best_idx] = Run{orig.a, mid, false};
                        runs.insert(runs.begin() + static_cast<std::ptrdiff_t>(best_idx + 1), Run{mid, orig.b, false});
                    }

                    for (const auto& rn : runs) {
                        std::string chunk = concat_lines(rn.a, rn.b);
                        // NEVER apply keyword force-keep to repetitive bulk runs (stops WARN/JP bulk bypass!).
                        std::string reason;
                        if (cfg.force_keep && rn.rare) {
                            reason = check_force_keep(chunk);
                        }
                        spans.push_back(Span{spans.size(), rn.a, rn.b, std::move(chunk), !reason.empty(), reason, rn.rare});
                    }
                    used_template = true;
                }
            }
        }

        if (!used_template) {
            // Balanced line-aligned fallback (UTF-8 safe).
            const size_t num_blocks = std::min(mid_lines, max_blocks);
            const size_t base = mid_lines / num_blocks;
            const size_t rem = mid_lines % num_blocks;

            const size_t first_mid_span = spans.size();
            size_t cur = hdr_end;
            std::unordered_map<std::string, size_t> reason_counts;
            for (size_t b = 0; b < num_blocks; ++b) {
                const size_t take = base + (b < rem ? 1 : 0);
                const size_t next = cur + take;
                std::string chunk = concat_lines(cur, next);
                const std::string reason = cfg.force_keep ? check_force_keep(chunk) : std::string{};
                if (!reason.empty()) ++reason_counts[reason];
                spans.push_back(Span{spans.size(), cur, next, std::move(chunk), !reason.empty(), reason, false});
                cur = next;
            }
            // In balanced fallback mode, ignore any force_reason that matches >=40% of middle spans
            // (prevents repetitive JP "警告"/"例外" boilerplate from bypassing NPU d1 across the whole file!).
            for (size_t idx = first_mid_span; idx < spans.size(); ++idx) {
                if (spans[idx].force_keep && reason_counts[spans[idx].force_reason] * 10 >= num_blocks * 4) {
                    spans[idx].force_keep = false;
                    spans[idx].force_reason.clear();
                }
            }
        }
    }

    if (tail_start < n) {
        spans.push_back(Span{spans.size(), tail_start, n, concat_lines(tail_start, n), true, "tail", false});
    }
    return spans;
}

inline std::string format_span_tag(size_t one_based_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "S%02zu", one_based_id);
    return buf;
}

// Build strict d1:3b POST /v1/systemone payload!
// Interoperability note: the request and answer field names were checked against the FastFlowLM
// v1.0.18 server source (MIT): src/common/AutoDecisionModel/d1_decision_model.cpp and
// src/common/decision/d1_contract.cpp. No FastFlowLM code is copied here.
//   - For d1:3b (tree == true), ONLY keys {"state", "questions", "media", "model"} are allowed!
//   - NEVER include score_readout, abstain_below, or set_size (causes HTTP 422!).
//   - Keep `questions` at 16 or fewer: the d1 model config sets d1_set_size = 16, and a larger
//     set is split into more NPU passes.
inline std::string build_systemone_payload(
    const std::vector<Span>& spans,
    const std::vector<size_t>& uncertain_indices,
    std::string_view user_query,
    const PruneConfig& cfg,
    bool include_router_heads,
    std::vector<std::string>& out_qnames) {

    out_qnames.clear();

    // Build shared state with explicit [S01]..[S16] tags around uncertain spans.
    // Force-kept spans are included as unlabeled context (bounded) so d1 understands structure.
    std::string state;
    state.reserve(cfg.max_npu_chars + 1024);
    if (!user_query.empty()) {
        state += "USER TASK:\n";
        state += utf8_truncate(user_query, 600);
        state += "\n\n";
    }
    state += "TOOL OUTPUT SECTIONS:\n";

    std::unordered_map<size_t, std::string> tag_of;
    for (size_t i = 0; i < uncertain_indices.size(); ++i) {
        tag_of[uncertain_indices[i]] = format_span_tag(i + 1);
    }

    // Calculate safe per-span preview cap WITHOUT ever silently truncating short/outlier spans!
    size_t outlier_bytes = 0;
    size_t non_outlier_count = 0;
    for (size_t idx : uncertain_indices) {
        if (spans[idx].is_outlier && spans[idx].text.size() <= 4000) {
            outlier_bytes += spans[idx].text.size();
        } else {
            ++non_outlier_count;
        }
    }
    const size_t avail_for_bulk = (cfg.max_npu_chars > outlier_bytes) ? (cfg.max_npu_chars - outlier_bytes) : 0;
    const size_t bulk_cap = std::max<size_t>(600, avail_for_bulk / std::max<size_t>(1, non_outlier_count));

    for (const auto& sp : spans) {
        auto it = tag_of.find(sp.index);
        if (it != tag_of.end()) {
            state += "[" + it->second + "]\n";
            // Never middle-truncate outlier spans <= 4000 bytes (protects rare needles from silent loss!).
            const size_t per_cap = (sp.is_outlier && sp.text.size() <= 4000) ? 4000 : bulk_cap;
            if (sp.text.size() > per_cap) {
                state += utf8_truncate(sp.text, per_cap / 2);
                state += "\n... (middle truncated for scoring) ...\n";
                state += utf8_suffix(sp.text, per_cap / 2);
            } else {
                state += sp.text;
            }
            if (!state.empty() && state.back() != '\n') state.push_back('\n');
            state += "[/" + it->second + "]\n";
        } else if (sp.force_reason == "header" || sp.force_reason == "tail") {
            state += "[CONTEXT:" + sp.force_reason + "]\n";
            state += utf8_truncate(sp.text, 600);
            if (!state.empty() && state.back() != '\n') state.push_back('\n');
        }
    }

    json::Value questions = json::Value::make_object();
    const bool use_jp = (cfg.rubric == "jp");
    const std::string q_anchor = utf8_truncate(user_query, 180);

    for (size_t i = 0; i < uncertain_indices.size(); ++i) {
        const std::string tag = format_span_tag(i + 1);
        const std::string qname = "keep_" + to_lower_ascii(tag);
        out_qnames.push_back(qname);

        json::Value q = json::Value::make_object();
        q.set("type", json::Value::make_string("noul"));
        if (use_jp) {
            std::string instr = "セクション [" + tag + "] の中の「たった1行でも」";
            if (!q_anchor.empty()) instr += "課題「" + q_anchor + "」";
            else instr += "USER TASK ";
            instr += "の回答・異常検出・原因特定・固有IDや設定値の確認に必要ですか？（大部分がノイズ行でも1行でも必要ならYes）";
            q.set("instructions", json::Value::make_string(std::move(instr)));
            json::Value crit = json::Value::make_object();
            crit.set("true", json::Value::make_string("1行以上がUSER TASKに関連する、または他と異なる異常・エラー・警告・差分・数値・固有ID・重要定義を含む"));
            crit.set("false", json::Value::make_string("セクション内のすべての行が完全に同一の定型ログ・進捗表示・USER TASKと無関係な通常行のみ"));
            q.set("criteria", std::move(crit));
        } else {
            std::string instr = q_anchor.empty()
                ? ("Does section [" + tag + "] contain ANY single line, record, identifier, anomaly, error, or fact relevant to USER TASK? Answer yes even if most lines in [" + tag + "] are routine noise.")
                : ("Task: " + q_anchor + " — Does section [" + tag + "] contain ANY single line, record, identifier, anomaly, error, or fact relevant to this task? Answer yes even if most lines are routine.");
            q.set("instructions", json::Value::make_string(std::move(instr)));
            json::Value crit = json::Value::make_object();
            crit.set("true", json::Value::make_string("At least ONE line in the section is unusual, matches the task, or contains a specific fact, code match, diff, identifier, warning, error, or anomaly"));
            crit.set("false", json::Value::make_string("EVERY single line in the section is purely repetitive boilerplate, routine healthy/ok logs, progress bars, or completely unrelated to the task"));
            q.set("criteria", std::move(crit));
        }
        questions.set(qname, std::move(q));
    }

    if (include_router_heads) {
        json::Value qe = json::Value::make_object();
        qe.set("type", json::Value::make_string("choice"));
        qe.set("instructions", json::Value::make_string("How much reasoning effort does the user task require?"));
        json::Value ce = json::Value::make_object();
        ce.set("lookup", json::Value::make_string("Simple factual lookup, formatting, or single-line edit"));
        ce.set("normal", json::Value::make_string("Standard coding, explanation, or Q&A task"));
        ce.set("deep", json::Value::make_string("Complex multi-step debugging, architecture, or proof"));
        qe.set("criteria", std::move(ce));
        questions.set("route_effort", std::move(qe));

        json::Value qd = json::Value::make_object();
        qd.set("type", json::Value::make_string("choice"));
        qd.set("instructions", json::Value::make_string("What is the primary output style needed?"));
        json::Value cd = json::Value::make_object();
        cd.set("jp_prose", json::Value::make_string("Japanese natural language prose or explanation"));
        cd.set("code_json", json::Value::make_string("Source code, shell command, diff, or strict JSON"));
        cd.set("mixed", json::Value::make_string("Mixed Japanese prose and code/technical output"));
        qd.set("criteria", std::move(cd));
        questions.set("route_domain", std::move(qd));
    }

    json::Value body = json::Value::make_object();
    body.set("state", json::Value::make_string(std::move(state)));
    body.set("questions", std::move(questions));
    if (!cfg.model_tag.empty()) {
        body.set("model", json::Value::make_string(cfg.model_tag));
    }
    return json::dump(body);
}

inline std::string build_router_only_payload(std::string_view user_query, const std::string& model_tag) {
    json::Value questions = json::Value::make_object();

    json::Value qe = json::Value::make_object();
    qe.set("type", json::Value::make_string("choice"));
    qe.set("instructions", json::Value::make_string("How much reasoning effort does the user task require?"));
    json::Value ce = json::Value::make_object();
    ce.set("lookup", json::Value::make_string("Simple factual lookup, formatting, or single-line edit"));
    ce.set("normal", json::Value::make_string("Standard coding, explanation, or Q&A task"));
    ce.set("deep", json::Value::make_string("Complex multi-step debugging, architecture, or proof"));
    qe.set("criteria", std::move(ce));
    questions.set("route_effort", std::move(qe));

    json::Value qd = json::Value::make_object();
    qd.set("type", json::Value::make_string("choice"));
    qd.set("instructions", json::Value::make_string("What is the primary output style needed?"));
    json::Value cd = json::Value::make_object();
    cd.set("jp_prose", json::Value::make_string("Japanese natural language prose or explanation"));
    cd.set("code_json", json::Value::make_string("Source code, shell command, diff, or strict JSON"));
    cd.set("mixed", json::Value::make_string("Mixed Japanese prose and code/technical output"));
    qd.set("criteria", std::move(cd));
    questions.set("route_domain", std::move(qd));

    json::Value body = json::Value::make_object();
    body.set("state", json::Value::make_string(utf8_truncate(user_query, 2000)));
    body.set("questions", std::move(questions));
    if (!model_tag.empty()) {
        body.set("model", json::Value::make_string(model_tag));
    }
    return json::dump(body);
}

inline void parse_router_answers(const json::Value& answers, RouteDecision& out) {
    if (const auto* e = answers.get("route_effort"); e && e->is_object()) {
        const std::string c = e->get_string_or("choice", "normal");
        out.effort = c;
        if (c == "lookup") out.reasoning_budget = 0;
        else if (c == "normal") out.reasoning_budget = -1; // leave default
        else if (c == "deep") out.reasoning_budget = -1;
        out.ran = true;
    }
    if (const auto* d = answers.get("route_domain"); d && d->is_object()) {
        const std::string c = d->get_string_or("choice", "mixed");
        out.domain = c;
        if (c == "jp_prose") {
            out.spec_n_max = 1; // JP prose prefers lower speculative depth
            out.jp_guard = true;
        } else if (c == "code_json") {
            out.spec_n_max = 3; // Code/JSON benefits from deeper speculative depth
            out.jp_guard = false;
        } else {
            out.spec_n_max = 2;
            out.jp_guard = true;
        }
        out.ran = true;
    }
}

inline std::string reconstruct_pruned_text(const std::vector<Span>& spans,
                                           const std::vector<bool>& keep,
                                           size_t& out_kept_count) {
    out_kept_count = 0;
    std::string out;
    size_t dropped_chars = 0;
    size_t dropped_lines = 0;

    auto flush_dropped = [&]() {
        if (dropped_chars == 0) return;
        if (!out.empty() && out.back() != '\n') out.push_back('\n');
        out += std::string(kPrunedMarkerPrefix) + std::to_string(dropped_chars) +
               " chars / " + std::to_string(dropped_lines) + " lines " +
               std::string(kPrunedMarkerSuffix) + "\n";
        dropped_chars = 0;
        dropped_lines = 0;
    };

    for (size_t i = 0; i < spans.size(); ++i) {
        if (keep[i]) {
            flush_dropped();
            out += spans[i].text;
            ++out_kept_count;
        } else {
            dropped_chars += spans[i].text.size();
            dropped_lines += (spans[i].end_line - spans[i].start_line);
        }
    }
    flush_dropped();
    return out;
}

// Immutable KV-safe LRU cache!
// Key = session_id + "\0" + tool_call_id + "\0" + sha256(raw_content).
// CRITICAL: Also pins RAW fallback results on NPU error so Turn t+1 stays 100%
// byte-identical to Turn t (zero Qwen4 KV prefix invalidation even on blips!).
class ImmutablePruneCache {
public:
    struct Entry {
        std::string text;
        size_t span_count = 0;
        size_t kept_count = 0;
        bool was_fallback = false;
    };

    explicit ImmutablePruneCache(size_t max_entries = 4096, size_t max_bytes = 128u * 1024u * 1024u)
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    static std::string make_key(std::string_view session_id,
                                std::string_view tool_call_id,
                                std::string_view raw_content) {
        std::string k;
        k.reserve(session_id.size() + tool_call_id.size() + 68);
        k.append(session_id);
        k.push_back('\0');
        k.append(tool_call_id);
        k.push_back('\0');
        k.append(Sha256::hex(raw_content));
        return k;
    }

    bool get(const std::string& key, Entry& out) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        out = it->second.entry;
        return true;
    }

    void put(const std::string& key, Entry entry) {
        const size_t entry_bytes = key.size() + entry.text.size();
        if (entry_bytes > max_bytes_ / 2) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = map_.find(key); it != map_.end()) {
            // IMMUTABILITY: never overwrite an already-committed turn entry!
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            return;
        }
        while (!lru_.empty() && (map_.size() >= max_entries_ || total_bytes_ + entry_bytes > max_bytes_)) {
            const std::string& victim = lru_.back();
            auto vit = map_.find(victim);
            if (vit != map_.end()) {
                total_bytes_ -= (vit->first.size() + vit->second.entry.text.size());
                map_.erase(vit);
            }
            lru_.pop_back();
        }
        lru_.push_front(key);
        total_bytes_ += entry_bytes;
        map_.emplace(key, Node{std::move(entry), lru_.begin()});
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return map_.size();
    }

private:
    struct Node {
        Entry entry;
        std::list<std::string>::iterator lru_it;
    };

    size_t max_entries_;
    size_t max_bytes_;
    size_t total_bytes_ = 0;
    mutable std::mutex mu_;
    std::list<std::string> lru_;
    std::unordered_map<std::string, Node> map_;
};

inline bool starts_with_json_object(std::string_view sv) {
    size_t i = 0;
    while (i < sv.size() && (sv[i] == ' ' || sv[i] == '\t' || sv[i] == '\r' || sv[i] == '\n')) ++i;
    return i < sv.size() && sv[i] == '{';
}

// Extract mutable pointers to long multiline string payloads wrapped inside a JSON tool envelope
// (e.g. JSON-enveloped read_file {"content":"...\n..."}, terminal {"output":"...\n...","exit_code":0},
// web_extract {"results":[{"content":"...\n..."}]}). Preserves all metadata and outer JSON validity.
inline std::vector<std::string*> extract_json_envelope_targets(json::Value& env,
                                                               size_t min_chars,
                                                               size_t max_targets = 4) {
    std::vector<std::string*> out;
    if (!env.is_object() || max_targets == 0) return out;
    auto maybe_add = [&](json::Value& v) {
        if (out.size() >= max_targets) return;
        if (v.is_string() && v.str_val.size() >= min_chars &&
            v.str_val.find('\n') != std::string::npos) {
            out.push_back(&v.str_val);
        }
    };
    for (auto& kv : env.obj_val) {
        if (out.size() >= max_targets) break;
        if (kv.second.is_string()) {
            maybe_add(kv.second);
        } else if (kv.second.is_array()) {
            for (auto& elem : kv.second.arr_val) {
                if (out.size() >= max_targets) break;
                if (!elem.is_object()) continue;
                for (auto& sub : elem.obj_val) {
                    maybe_add(sub.second);
                    if (out.size() >= max_targets) break;
                }
            }
        }
    }
    return out;
}

} // namespace qwen4::npu
