// Original C++17 NPU Hybrid Gateway component — MIT License.
// Splits a tool output into spans and decides which ones to keep, by rules or by NPU scores.
//
// Interoperability note: the /v1/systemone request and answer field names were checked against the
// FastFlowLM v1.0.18 server source (MIT): src/common/AutoDecisionModel/d1_decision_model.cpp and
// src/common/decision/d1_contract.cpp. No FastFlowLM code is copied here.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "line_diff.hpp"
#include "mini_json.hpp"
#include "state_store.hpp"
#include "text_utils.hpp"

namespace qwen4::gw {

enum class Arm { A, B, C, D };

inline std::string arm_name(Arm a) {
    switch (a) {
        case Arm::A: return "A";
        case Arm::B: return "B";
        case Arm::C: return "C";
        case Arm::D: return "D";
    }
    return "A";
}

struct StageFlags {
    bool t0 = false;
    bool t1 = false;
    bool t2 = false;
    bool t3 = false;
    bool t4 = false;
    bool rules = false;     // decide by rules instead of NPU scores
    bool t5_shadow = false;
    bool t5_active = false;

    bool any_body_mutation() const {
        return t1 || t2 || t3 || t4 || rules || t5_shadow || t5_active;
    }

    bool any_prune_stage() const {
        return t2 || t3 || t4 || rules;
    }

    std::string to_string() const {
        std::vector<std::string> parts;
        if (t0) parts.emplace_back("t0");
        if (t1) parts.emplace_back("t1");
        if (t2) parts.emplace_back("t2");
        if (t3) parts.emplace_back("t3");
        if (t4) parts.emplace_back("t4");
        if (rules) parts.emplace_back("rules");
        if (t5_shadow) parts.emplace_back("t5_shadow");
        if (t5_active) parts.emplace_back("t5_active");
        std::string out;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += parts[i];
        }
        return out;
    }
};

inline StageFlags parse_stages(std::string_view spec) {
    StageFlags f;
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string tok = to_lower_ascii(trim_ws(
            spec.substr(pos, (comma == std::string_view::npos) ? std::string_view::npos : comma - pos)));
        if (tok == "t0") f.t0 = true;
        else if (tok == "t1") f.t1 = true;
        else if (tok == "t2") f.t2 = true;
        else if (tok == "t3") f.t3 = true;
        else if (tok == "t4") f.t4 = true;
        else if (tok == "rules") f.rules = true;
        else if (tok == "t5_shadow" || tok == "t5-shadow") f.t5_shadow = true;
        else if (tok == "t5_active" || tok == "t5-active") { f.t5_active = true; f.t5_shadow = false; }
        else if (tok == "all") { f.t0 = f.t1 = f.t2 = f.t3 = f.t4 = true; f.t5_shadow = true; }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return f;
}

struct ThresholdLookup {
    double threshold = 0.15;
    bool allow_prune = true; // false when conformal k == 0 / insufficient samples
    std::string matched_key = "default";
};

class ThresholdTable {
public:
    bool load_file(const std::string& path, std::string& err) {
        std::ifstream ifs(path);
        if (!ifs) {
            err = "failed to open thresholds file: " + path;
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return load_json(oss.str(), err);
    }

    bool load_json(std::string_view raw, std::string& err) {
        namespace json = qwen4::npu::json;
        json::Value root;
        if (!json::parse(raw, root, err) || !root.is_object()) {
            if (err.empty()) err = "thresholds JSON must be an object";
            return false;
        }
        std::unordered_map<std::string, ThresholdLookup> next;
        double def_th = default_threshold_;
        if (const auto* dv = root.get("default"); dv && dv->is_number()) {
            def_th = dv->num_val;
        }

        auto insert_entry = [&](const std::string& key, const json::Value& val) {
            ThresholdLookup lk;
            lk.matched_key = key;
            if (val.is_null()) {
                lk.allow_prune = false;
                lk.threshold = 1.0;
            } else if (val.is_number()) {
                if (val.num_val < 0.0) {
                    lk.allow_prune = false;
                    lk.threshold = 1.0;
                } else {
                    lk.allow_prune = true;
                    lk.threshold = val.num_val;
                }
            } else if (val.is_object()) {
                const bool insuf = val.get_bool_or("insufficient", false) ||
                                   (val.get("k") && val.get("k")->is_number() && val.get("k")->num_val <= 0);
                if (insuf || val.get("threshold") == nullptr || val.get("threshold")->is_null()) {
                    lk.allow_prune = false;
                    lk.threshold = 1.0;
                } else if (val.get("threshold")->is_number()) {
                    const double tv = val.get("threshold")->num_val;
                    lk.allow_prune = (tv >= 0.0);
                    lk.threshold = (tv >= 0.0) ? tv : 1.0;
                }
            } else {
                return;
            }
            next[to_lower_ascii(key)] = lk;
        };

        // Nested form: {"thresholds": {"terminal": {"ja": 0.18, "en": 0.12}}}
        if (const auto* nested = root.get("thresholds"); nested && nested->is_object()) {
            for (const auto& kv : nested->obj_val) {
                if (kv.second.is_object() && !kv.second.get("threshold") && !kv.second.get("k") &&
                    !kv.second.get("insufficient")) {
                    for (const auto& sub : kv.second.obj_val) {
                        insert_entry(kv.first + ":" + sub.first, sub.second);
                    }
                } else {
                    insert_entry(kv.first, kv.second);
                }
            }
        }
        // Flat form: {"terminal:ja": 0.18, "terminal:*": 0.16, "*:en": 0.12}
        for (const auto& kv : root.obj_val) {
            if (kv.first == "thresholds" || kv.first == "meta" || kv.first == "default") continue;
            if (kv.second.is_object() && !kv.second.get("threshold") && !kv.second.get("k") &&
                !kv.second.get("insufficient")) {
                for (const auto& sub : kv.second.obj_val) {
                    insert_entry(kv.first + ":" + sub.first, sub.second);
                }
            } else {
                insert_entry(kv.first, kv.second);
            }
        }

        default_threshold_ = def_th;
        entries_ = std::move(next);
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }

    ThresholdLookup lookup(std::string_view tool_type, std::string_view lang, double fallback_th) const {
        const std::string tt = to_lower_ascii(tool_type);
        const std::string lg = to_lower_ascii(lang);
        const std::array<std::string, 4> candidates = {
            tt + ":" + lg,
            tt + ":*",
            "*:" + lg,
            "*:*"
        };
        for (const auto& k : candidates) {
            if (auto it = entries_.find(k); it != entries_.end()) {
                return it->second;
            }
        }
        ThresholdLookup out;
        if (loaded_) {
            // No calibrated entry for this kind of output: do not prune.
            out.threshold = 1.0;
            out.allow_prune = false;
            out.matched_key = "unseen_stratum";
        } else {
            out.threshold = fallback_th;
            out.allow_prune = true;
            out.matched_key = "default";
        }
        return out;
    }

private:
    bool loaded_ = false;
    double default_threshold_ = 0.15;
    std::unordered_map<std::string, ThresholdLookup> entries_;
};

struct Span {
    size_t index = 0;       // 0-based index among ALL spans
    size_t start_line = 0;  // 0-based inclusive
    size_t end_line = 0;    // 0-based exclusive
    std::string text;
    bool force_keep = false;
    std::string force_reason;
    bool is_outlier = false;
};

struct PruneConfig {
    size_t min_prune_chars = 600;       // v31 compat short bypass
    size_t min_prune_tokens = 800;      // T2: leave shorter outputs alone
    size_t max_npu_chars = 64000;
    size_t header_keep_lines = 5;
    size_t tail_keep_lines = 20;
    size_t max_uncertain_spans = 16;    // d1:2b / d1:3b set_size=16
    double threshold = 0.15;
    bool template_segment = true;
    bool force_keep = true;             // used for v31 compat (Arm C) & pre-T3 ablation
    size_t rel_peak_topk = 2;           // v31 compat default (Arm C)
    double rel_peak_ratio = 1.65;       // v31 compat default (Arm C)
    double rel_peak_min_p = 0.05;       // Arm D min prob floor against pure-noise rescue (Arm C sets 1e-6!)
    size_t max_rereads_breaker = 6;     // T2: stop pruning a session after more re-reads than this
    bool anchor_cal = false;            // two calibration questions per call; no gain when tested, so off
    bool npu_sketch = true;             // fold 4+ lines of one pattern before scoring (never in arm C)
    bool t3_pre_keep = true;            // keep the best T3 match without scoring it (never in arm C)
    size_t question_task_bytes = 240;   // how much of the task each NPU question repeats (arm C: 180)
    std::string rubric = "en";
    std::string model_tag;
};

struct RouteDecision {
    bool ran = false;
    std::string effort = "normal";
    std::string domain = "mixed";
    int spec_n_max = 2;
    int reasoning_budget = -1;
    bool jp_guard = true;
};

struct PruneResult {
    std::string text;
    std::string action = "full"; // full | diff | pruned | bypass
    size_t raw_chars = 0;
    size_t pruned_chars = 0;
    size_t span_count = 0;
    size_t uncertain_count = 0;
    size_t kept_count = 0;
    bool bypassed = false;
    bool cache_hit = false;
    bool fallback = false;
    bool npu_called = false;
    size_t npu_call_count = 0;
    std::string raw_path;
    std::vector<std::string> raw_paths;
    std::string diff_base_call_id;
    bool cal_applied = false;
    double cal_pos = -1.0;
    double cal_neg = -1.0;
    double used_threshold = 0.15;
    std::string threshold_key = "default";
    std::string bypass_reason;
    double npu_ms = 0.0;
    RouteDecision route;
    std::vector<SpanLog> span_logs;
    std::vector<OmittedRange> omitted_ranges;
    std::string error;
};

// v31 marker (preserved verbatim for Arm C compatibility).
inline constexpr std::string_view kV31PrunedPrefix = "[... pruned ";
inline constexpr std::string_view kV31PrunedSuffix = " by NPU d1 ...]";

// v31 force-keep (ONLY used in Arm C or when T3 is OFF).
inline std::string check_v31_force_keep(std::string_view text) {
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

    static constexpr std::array<std::string_view, 8> kJaFatal = {
        "エラー", "失敗", "例外", "警告", "不一致", "未定義", "中断", "異常"
    };
    for (const auto kw : kJaFatal) {
        if (text.find(kw) != std::string_view::npos) return std::string("ja:") + std::string(kw);
    }
    return {};
}

inline size_t apply_contrast_relative_peak(const std::vector<size_t>& uncertain_indices,
                                           const std::unordered_map<size_t, double>& uncertain_prob,
                                           size_t top_k, double ratio, std::vector<bool>& keep,
                                           double min_p = 1e-6) {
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
    const double floor_p = std::max(std::max(1e-6, min_p), ratio * median_p);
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

inline std::vector<Span> split_into_spans(std::string_view raw,
                                          const PruneConfig& cfg,
                                          bool use_v31_static_force_keep) {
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
                if (freq[skels[j]] >= 3) ++rep_count;
                else is_rare[j] = true;
            }
            const bool has_rare = (rep_count < mid_lines);
            if (has_rare && rep_count * 10 >= mid_lines * 4) {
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
                        std::string reason;
                        if (use_v31_static_force_keep && cfg.force_keep && rn.rare) {
                            reason = check_v31_force_keep(chunk);
                        }
                        spans.push_back(Span{spans.size(), rn.a, rn.b, std::move(chunk), !reason.empty(), reason, rn.rare});
                    }
                    used_template = true;
                }
            }
        }

        if (!used_template) {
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
                const std::string reason = (use_v31_static_force_keep && cfg.force_keep)
                                               ? check_v31_force_keep(chunk)
                                               : std::string{};
                if (!reason.empty()) ++reason_counts[reason];
                spans.push_back(Span{spans.size(), cur, next, std::move(chunk), !reason.empty(), reason, false});
                cur = next;
            }
            if (use_v31_static_force_keep) {
                for (size_t idx = first_mid_span; idx < spans.size(); ++idx) {
                    if (spans[idx].force_keep && reason_counts[spans[idx].force_reason] * 10 >= num_blocks * 4) {
                        spans[idx].force_keep = false;
                        spans[idx].force_reason.clear();
                    }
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

// Folds repetitive lines so the decision model is not swamped by boilerplate.
// Non-repetitive lines (template cnt < 4) are preserved 100% verbatim.
// Repetitive template runs (cnt >= 4) keep first line, last line, numeric-outlier
// representative line(s) (up to 2 per template), and longest line (if longer),
// collapsing skipped bulk lines into "... (K more identical-pattern lines) ...".
inline std::string sketch_span_for_npu(std::string_view text) {
    const auto lines = split_lines_preserve(text);
    if (lines.size() < 4) return std::string(text);

    std::vector<std::string> skels;
    skels.reserve(lines.size());
    std::unordered_map<std::string, std::vector<size_t>> idxs_by_tpl;
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string sk = normalize_line_template(lines[i]);
        idxs_by_tpl[sk].push_back(i);
        skels.push_back(std::move(sk));
    }

    std::vector<bool> keep(lines.size(), true);
    for (const auto& kv : idxs_by_tpl) {
        const auto& idxs = kv.second;
        if (idxs.size() < 4) continue; // rare / non-repetitive template: keep 100%!
        for (size_t i : idxs) keep[i] = false;
        keep[idxs.front()] = true;
        keep[idxs.back()] = true;

        // Keep longest line if strictly longer than first/last (catches appended extra payload).
        size_t max_len_idx = idxs.front();
        for (size_t i : idxs) {
            if (lines[i].size() > lines[max_len_idx].size()) max_len_idx = i;
        }
        if (lines[max_len_idx].size() > std::max(lines[idxs.front()].size(), lines[idxs.back()].size())) {
            keep[max_len_idx] = true;
        }

        // Keep numeric-outlier representative line(s) (latency spikes, status/exit flips).
        std::vector<std::pair<size_t, std::vector<double>>> num_rows;
        num_rows.reserve(idxs.size());
        for (size_t i : idxs) {
            num_rows.emplace_back(i, extract_line_numbers(lines[i]));
        }
        for (size_t oi : find_template_numeric_outliers(num_rows, 2)) {
            keep[oi] = true;
        }
    }

    std::string out;
    out.reserve(std::min<size_t>(text.size(), 8192));
    size_t skipped = 0;
    auto flush_skipped = [&]() {
        if (skipped == 0) return;
        out += "... (" + std::to_string(skipped) + " more identical-pattern lines) ...\n";
        skipped = 0;
    };
    for (size_t i = 0; i < lines.size(); ++i) {
        if (keep[i]) {
            flush_skipped();
            out += lines[i];
            if (!out.empty() && out.back() != '\n') out.push_back('\n');
        } else {
            ++skipped;
        }
    }
    flush_skipped();
    return (out.size() < text.size()) ? out : std::string(text);
}

// Build strict d1:2b / d1:3b POST /v1/systemone payload (total questions <= 16).
inline std::string build_systemone_payload(
    const std::vector<Span>& spans,
    const std::vector<size_t>& uncertain_indices,
    std::string_view anchor_query,
    const PruneConfig& cfg,
    bool include_router_heads,
    bool include_cal_anchors,
    std::vector<std::string>& out_qnames) {

    namespace json = qwen4::npu::json;
    out_qnames.clear();

    std::string state;
    state.reserve(cfg.max_npu_chars + 1024);
    if (!anchor_query.empty()) {
        state += "USER TASK:\n";
        state += utf8_truncate_bytes(anchor_query, 600);
        state += "\n\n";
    }
    state += "TOOL OUTPUT SECTIONS:\n";

    std::unordered_map<size_t, std::string> tag_of;
    for (size_t i = 0; i < uncertain_indices.size(); ++i) {
        tag_of[uncertain_indices[i]] = format_span_tag(i + 1);
    }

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
            const std::string body_src = cfg.npu_sketch ? sketch_span_for_npu(sp.text) : sp.text;
            const size_t per_cap = (sp.is_outlier && body_src.size() <= 4000) ? 4000 : bulk_cap;
            if (body_src.size() > per_cap) {
                state += utf8_truncate_bytes(body_src, per_cap / 2);
                state += "\n... (middle truncated for scoring) ...\n";
                state += utf8_suffix_bytes(body_src, per_cap / 2);
            } else {
                state += body_src;
            }
            if (!state.empty() && state.back() != '\n') state.push_back('\n');
            state += "[/" + it->second + "]\n";
        } else if (sp.force_reason == "header" || sp.force_reason == "tail") {
            state += "[CONTEXT:" + sp.force_reason + "]\n";
            state += utf8_truncate_bytes(sp.text, 600);
            if (!state.empty() && state.back() != '\n') state.push_back('\n');
        }
    }

    if (include_cal_anchors) {
        const std::string pos_quote = anchor_query.empty()
            ? "Find the exact failure reason and affected identifier requested by the user task."
            : utf8_truncate_bytes(anchor_query, 300);
        state += "[CAL_POS]\n" + pos_quote + "\n[/CAL_POS]\n";
        state += "[CAL_NEG]\n1970-01-01T00:00:00Z DEBUG heartbeat noop idle tick=0 status=ok\n[/CAL_NEG]\n";
    }

    json::Value questions = json::Value::make_object();
    const bool use_jp = (cfg.rubric == "jp");
    const std::string q_anchor = utf8_truncate_bytes(anchor_query, cfg.question_task_bytes);

    auto add_noul = [&](const std::string& qname, const std::string& tag) {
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
    };

    for (size_t i = 0; i < uncertain_indices.size(); ++i) {
        const std::string tag = format_span_tag(i + 1);
        const std::string qname = "keep_" + to_lower_ascii(tag);
        out_qnames.push_back(qname);
        add_noul(qname, tag);
    }

    if (include_cal_anchors) {
        add_noul("cal_pos", "CAL_POS");
        add_noul("cal_neg", "CAL_NEG");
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
    namespace json = qwen4::npu::json;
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
    body.set("state", json::Value::make_string(utf8_truncate_bytes(user_query, 2000)));
    body.set("questions", std::move(questions));
    if (!model_tag.empty()) {
        body.set("model", json::Value::make_string(model_tag));
    }
    return json::dump(body);
}

inline void parse_router_answers(const qwen4::npu::json::Value& answers, RouteDecision& out) {
    if (const auto* e = answers.get("route_effort"); e && e->is_object()) {
        const std::string c = e->get_string_or("choice", "normal");
        out.effort = c;
        if (c == "lookup") out.reasoning_budget = 0;
        else out.reasoning_budget = -1;
        out.ran = true;
    }
    if (const auto* d = answers.get("route_domain"); d && d->is_object()) {
        const std::string c = d->get_string_or("choice", "mixed");
        out.domain = c;
        if (c == "jp_prose") {
            out.spec_n_max = 1;
            out.jp_guard = true;
        } else if (c == "code_json") {
            out.spec_n_max = 2; // llama-server :8080 clamps speculative.n_max to [0,2]
            out.jp_guard = false;
        } else {
            out.spec_n_max = 2;
            out.jp_guard = true;
        }
        out.ran = true;
    }
}

// Reconstruct pruned text with either T2 demand-paged stub (use_t2_stub=true)
// or v31 legacy marker (use_t2_stub=false).
inline std::string reconstruct_text(const std::vector<Span>& spans,
                                    const std::vector<std::string>& all_lines,
                                    const std::vector<bool>& keep,
                                    bool use_t2_stub,
                                    std::string_view raw_path,
                                    size_t& out_kept_count,
                                    std::vector<OmittedRange>& out_omitted) {
    out_kept_count = 0;
    out_omitted.clear();
    std::string out;

    size_t drop_chars = 0;
    size_t drop_start = 0;
    size_t drop_end = 0; // exclusive 0-based
    bool in_drop = false;

    auto flush_dropped = [&]() {
        if (!in_drop || drop_end <= drop_start) return;
        const size_t n_lines = drop_end - drop_start;
        if (!out.empty() && out.back() != '\n') out.push_back('\n');
        if (use_t2_stub) {
            const size_t s1 = drop_start + 1;
            const size_t e1 = drop_end; // inclusive 1-based
            const BlockTemplateSummary info = summarize_block_template_info(all_lines, drop_start, drop_end);
            const std::string rp = raw_path.empty() ? "(未保存)" : std::string(raw_path);
            if (info.is_strict_uniform()) {
                out += "[省略 " + std::to_string(n_lines) + " 行: " +
                       std::to_string(s1) + "-" + std::to_string(e1) + " 行目。内容: 全" +
                       std::to_string(info.total_nonempty) + "行が同一定型「" + info.best_tpl +
                       "」。不足時のみ全文: " + rp + " を offset=" + std::to_string(s1) +
                       " limit=" + std::to_string(n_lines) + " で読めます]\n";
            } else {
                out += "[省略 " + std::to_string(n_lines) + " 行: " +
                       std::to_string(s1) + "-" + std::to_string(e1) + " 行目。内容: 主に「" +
                       info.best_tpl + "」（" + std::to_string(info.best_cnt) + "/" +
                       std::to_string(info.total_nonempty) + "行）。必要時のみ全文: " + rp +
                       " を offset=" + std::to_string(s1) + " limit=" + std::to_string(n_lines) +
                       " で読めます]\n";
            }
            out_omitted.push_back(OmittedRange{s1, e1});
        } else {
            out += std::string(kV31PrunedPrefix) + std::to_string(drop_chars) +
                   " chars / " + std::to_string(n_lines) + " lines " +
                   std::string(kV31PrunedSuffix) + "\n";
            out_omitted.push_back(OmittedRange{drop_start + 1, drop_end});
        }
        in_drop = false;
        drop_chars = 0;
    };

    for (size_t i = 0; i < spans.size(); ++i) {
        if (keep[i]) {
            flush_dropped();
            out += spans[i].text;
            ++out_kept_count;
        } else {
            if (!in_drop) {
                drop_start = spans[i].start_line;
                in_drop = true;
            }
            drop_end = spans[i].end_line;
            drop_chars += spans[i].text.size();
        }
    }
    flush_dropped();
    return out;
}

// Build T3 dynamic intent anchor string (priority-ordered concatenation up to ~600B UTF-8):
//   Priority 1: prev_thinking_tail_200 (Unicode codepoints)
//   Priority 2: tool_args
//   Priority 3: latest user_query
inline std::string build_t3_anchor(std::string_view prev_thinking_tail_200,
                                   std::string_view tool_args,
                                   std::string_view user_query) {
    const std::string th = trim_ws(utf8_suffix_codepoints(prev_thinking_tail_200, 200));
    const std::string ta = trim_ws(tool_args);
    const std::string uq = trim_ws(user_query);
    std::string out;
    auto append_part = [&](const std::string& p) {
        if (p.empty() || out.size() >= 600) return;
        if (!out.empty()) out.push_back(' ');
        const size_t rem = 600 - out.size();
        out += utf8_truncate_bytes(p, rem);
    };
    append_part(th);
    append_part(ta);
    append_part(uq);
    return out;
}

// Drop boilerplate terms that appear in >= 40% of middle spans.
inline std::vector<std::string> filter_rare_terms(const std::vector<Span>& spans,
                                                  const std::vector<std::string>& terms) {
    if (terms.empty()) return {};
    std::vector<size_t> mid_indices;
    mid_indices.reserve(spans.size());
    for (const auto& sp : spans) {
        if (sp.force_reason != "header" && sp.force_reason != "tail") mid_indices.push_back(sp.index);
    }
    if (mid_indices.size() < 3) return terms;
    std::vector<std::string> rare;
    rare.reserve(terms.size());
    for (const auto& t : terms) {
        size_t df = 0;
        for (size_t idx : mid_indices) {
            if (to_lower_ascii(spans[idx].text).find(t) != std::string::npos) ++df;
        }
        if (df * 10 < mid_indices.size() * 4) {
            rare.push_back(t);
        }
    }
    return rare;
}

// Rescue the single uncertain/middle span with the strictly highest rare term-match score > 0.
// Returns index rescued, or spans.size() if none matched.
inline size_t apply_t3_term_anchor(const std::vector<Span>& spans,
                                   const std::vector<std::string>& terms,
                                   std::vector<bool>& keep) {
    const auto rare_terms = filter_rare_terms(spans, terms);
    if (rare_terms.empty()) return spans.size();
    size_t best_idx = spans.size();
    size_t best_score = 0;
    for (const auto& sp : spans) {
        if (sp.force_reason == "header" || sp.force_reason == "tail") continue;
        const size_t sc = score_term_matches(sp.text, rare_terms);
        if (sc > best_score) {
            best_score = sc;
            best_idx = sp.index;
        }
    }
    if (best_idx < spans.size() && best_score > 0) {
        keep[best_idx] = true;
        return best_idx;
    }
    return spans.size();
}

// Rules used instead of NPU scores:
//   - keeps header/tail & template outliers
//   - keeps ALL middle spans matching ANY rare query/thinking/args term (DF < 40%)
//   - keeps rare ASCII fatal markers (DF < 40%)
inline size_t apply_rules_keep(const std::vector<Span>& spans,
                                        const std::vector<std::string>& terms,
                                        std::vector<bool>& keep,
                                        std::vector<std::string>& out_reasons) {
    out_reasons.assign(spans.size(), {});
    std::vector<size_t> mid_indices;
    for (const auto& sp : spans) {
        if (sp.force_reason == "header" || sp.force_reason == "tail") {
            keep[sp.index] = true;
            out_reasons[sp.index] = sp.force_reason;
        } else {
            mid_indices.push_back(sp.index);
        }
    }
    const auto rare_terms = filter_rare_terms(spans, terms);
    static constexpr std::array<std::string_view, 14> kRareAsciiFatal = {
        "error:", "[error]", "fatal:", "panic:", "traceback", "exception",
        "failed", "failure", "assertion", "sigsegv", "oom-killer", "oomkilled",
        "syntaxerror", "typeerror"
    };
    std::vector<std::string_view> active_fatal;
    if (mid_indices.size() >= 3) {
        for (const auto kw : kRareAsciiFatal) {
            size_t df = 0;
            for (size_t idx : mid_indices) {
                if (to_lower_ascii(spans[idx].text).find(kw) != std::string::npos) ++df;
            }
            if (df > 0 && df * 10 < mid_indices.size() * 4) active_fatal.push_back(kw);
        }
    }
    size_t kept_mid = 0;
    for (size_t idx : mid_indices) {
        const auto& sp = spans[idx];
        if (sp.is_outlier) {
            keep[idx] = true;
            out_reasons[idx] = "rule_outlier";
            ++kept_mid;
            continue;
        }
        if (!rare_terms.empty() && score_term_matches(sp.text, rare_terms) > 0) {
            keep[idx] = true;
            out_reasons[idx] = "rule_rare_term";
            ++kept_mid;
            continue;
        }
        const std::string low = to_lower_ascii(sp.text);
        for (const auto kw : active_fatal) {
            if (low.find(kw) != std::string::npos) {
                keep[idx] = true;
                out_reasons[idx] = std::string("rule_fatal:") + std::string(kw);
                ++kept_mid;
                break;
            }
        }
    }
    return kept_mid;
}

// Optional two-question calibration: affine logit map from (l_neg, l_pos) -> (-2, +2).
inline bool apply_batch_anchor_calibration(double raw_pos, double raw_neg,
                                           std::unordered_map<size_t, double>& probs) {
    const double l_pos = logit(raw_pos);
    const double l_neg = logit(raw_neg);
    const double span = l_pos - l_neg;
    if (!std::isfinite(span) || span <= 0.5) {
        return false; // fail-safe: anchors not clearly separated
    }
    const double mid = 0.5 * (l_pos + l_neg);
    const double scale = 0.25 * span;
    for (auto& kv : probs) {
        const double l = logit(kv.second);
        kv.second = sigmoid((l - mid) / scale);
    }
    return true;
}

inline bool starts_with_json_object(std::string_view sv) {
    size_t i = 0;
    while (i < sv.size() && (sv[i] == ' ' || sv[i] == '\t' || sv[i] == '\r' || sv[i] == '\n')) ++i;
    return i < sv.size() && sv[i] == '{';
}

inline bool is_meta_json_key(std::string_view key) {
    const std::string lk = to_lower_ascii(key);
    return lk == "url" || lk == "href" || lk == "source" || lk == "error" ||
           lk == "id" || lk == "tool_call_id" || lk == "hash" || lk == "sha256";
}

inline void collect_json_envelope_targets_rec(qwen4::npu::json::Value& node,
                                                size_t min_chars,
                                                size_t max_targets,
                                                size_t depth,
                                                std::vector<std::string*>& out) {
    if (out.size() >= max_targets || depth > 6) return;
    if (node.is_object()) {
        for (auto& kv : node.obj_val) {
            if (out.size() >= max_targets) break;
            if (is_meta_json_key(kv.first)) continue;
            if (kv.second.is_string()) {
                if (kv.second.str_val.size() >= min_chars) {
                    out.push_back(&kv.second.str_val);
                }
            } else if (kv.second.is_object() || kv.second.is_array()) {
                collect_json_envelope_targets_rec(kv.second, min_chars, max_targets, depth + 1, out);
            }
        }
    } else if (node.is_array()) {
        for (auto& elem : node.arr_val) {
            if (out.size() >= max_targets) break;
            if (elem.is_object() || elem.is_array()) {
                collect_json_envelope_targets_rec(elem, min_chars, max_targets, depth + 1, out);
            }
        }
    }
}

inline std::vector<std::string*> extract_json_envelope_targets(qwen4::npu::json::Value& env,
                                                               size_t min_chars,
                                                               size_t max_targets = 8) {
    std::vector<std::string*> out;
    if (!env.is_object() || max_targets == 0) return out;
    collect_json_envelope_targets_rec(env, min_chars, max_targets, 0, out);
    return out;
}

inline qwen4::npu::json::Value* find_object_array_for_item_prune(qwen4::npu::json::Value& node,
                                                                 size_t min_items = 6,
                                                                 size_t depth = 0) {
    if (depth > 6) return nullptr;
    if (node.is_array()) {
        if (node.arr_val.size() >= min_items) {
            bool all_obj = true;
            for (const auto& el : node.arr_val) {
                if (!el.is_object()) { all_obj = false; break; }
            }
            if (all_obj) return &node;
        }
        return nullptr;
    }
    if (node.is_object()) {
        for (auto& kv : node.obj_val) {
            if (is_meta_json_key(kv.first)) continue;
            if (auto* found = find_object_array_for_item_prune(kv.second, min_items, depth + 1)) {
                return found;
            }
        }
    }
    return nullptr;
}

struct ItemPruneResult {
    bool pruned = false;
    size_t total_items = 0;
    size_t kept_items = 0;
    size_t omitted_items = 0;
    std::string saved_path;
    std::vector<OmittedRange> omitted_ranges;
};

// Item-level rule-based pruning for arrays of JSON objects (e.g. search results whose individual
// fields are each too short for per-field line pruning). Keeps the first 2 items, last 1 item,
// middle items matching rare anchor terms (DF < 40%), and rare template outliers.
// save_vault_fn stores the full wrapped text and returns its path; empty return cancels pruning.
inline ItemPruneResult prune_json_object_array_steelman(
    qwen4::npu::json::Value& arr,
    const std::vector<std::string>& anchor_terms,
    const std::function<std::string(std::string_view)>& save_vault_fn) {
    namespace json = qwen4::npu::json;
    ItemPruneResult res;
    if (!arr.is_array() || !save_vault_fn) return res;
    const size_t n = arr.arr_val.size();
    res.total_items = n;
    res.kept_items = n;
    if (n < 6) return res;

    std::vector<std::string> item_texts;
    std::vector<std::string> item_tpls;
    std::vector<size_t> item_start(n, 0);
    std::vector<size_t> item_end(n, 0);
    item_texts.reserve(n);
    item_tpls.reserve(n);

    std::string vault_text;
    size_t cur_line = 1;
    for (size_t i = 0; i < n; ++i) {
        std::string dumped = json::dump(arr.arr_val[i]);
        std::string wrapped = wrap_long_lines_utf8(dumped, 1800, 320);
        if (wrapped.empty() || wrapped.back() != '\n') wrapped.push_back('\n');
        const size_t nlines = std::max<size_t>(1, count_lines(wrapped));
        item_start[i] = cur_line;
        item_end[i] = cur_line + nlines - 1;
        cur_line += nlines;
        vault_text += wrapped;
        item_tpls.push_back(normalize_line_template(dumped));
        item_texts.push_back(to_lower_ascii(dumped));
    }

    const size_t mid_begin = 2;
    const size_t mid_end = n - 1;
    const size_t mid_count = (mid_end > mid_begin) ? (mid_end - mid_begin) : 0;
    if (mid_count < 3) return res;

    std::vector<std::string> rare_terms;
    for (const auto& t : anchor_terms) {
        size_t df = 0;
        for (size_t i = mid_begin; i < mid_end; ++i) {
            if (item_texts[i].find(t) != std::string::npos) ++df;
        }
        if (df > 0 && df * 10 < mid_count * 4) {
            rare_terms.push_back(t);
        }
    }

    std::unordered_map<std::string, size_t> tpl_freq;
    for (size_t i = mid_begin; i < mid_end; ++i) {
        ++tpl_freq[item_tpls[i]];
    }
    size_t repetitive_cnt = 0;
    for (size_t i = mid_begin; i < mid_end; ++i) {
        if (tpl_freq[item_tpls[i]] >= 3) ++repetitive_cnt;
    }
    const bool has_repetitive_tpl = (repetitive_cnt * 10 >= mid_count * 4);

    std::vector<bool> keep(n, false);
    keep[0] = true;
    keep[1] = true;
    keep[n - 1] = true;
    size_t kept_mid = 0;
    for (size_t i = mid_begin; i < mid_end; ++i) {
        if (!rare_terms.empty() && score_term_matches(item_texts[i], rare_terms) > 0) {
            keep[i] = true;
            ++kept_mid;
            continue;
        }
        if (has_repetitive_tpl && tpl_freq[item_tpls[i]] < 3) {
            keep[i] = true;
            ++kept_mid;
            continue;
        }
    }
    if (kept_mid == 0 || kept_mid == mid_count) {
        return res;
    }

    const std::string saved_path = save_vault_fn(vault_text);
    if (saved_path.empty()) return res;

    json::Value out_arr = json::Value::make_array();
    size_t i = 0;
    size_t kept_total = 0;
    size_t omitted_total = 0;
    while (i < n) {
        if (keep[i]) {
            out_arr.arr_val.push_back(std::move(arr.arr_val[i]));
            ++kept_total;
            ++i;
            continue;
        }
        const size_t run_a = i;
        while (i < n && !keep[i]) ++i;
        const size_t run_b = i;
        const size_t count = run_b - run_a;
        const size_t l1 = item_start[run_a];
        const size_t l2 = item_end[run_b - 1];
        const size_t nlines = l2 - l1 + 1;

        std::string stub = "[省略 " + std::to_string(nlines) + " 行: " +
                           std::to_string(l1) + "-" + std::to_string(l2) +
                           " 行目。内容: 検索結果 " + std::to_string(count) +
                           " 件を省略。必要時のみ全文: " + saved_path +
                           " を offset=" + std::to_string(l1) +
                           " limit=" + std::to_string(nlines) + " で読めます]";
        json::Value om = json::Value::make_object();
        om.set("omitted", json::Value::make_string(std::move(stub)));
        out_arr.arr_val.push_back(std::move(om));
        res.omitted_ranges.push_back(OmittedRange{l1, l2});
        omitted_total += count;
    }

    arr = std::move(out_arr);
    res.pruned = (omitted_total > 0);
    res.kept_items = kept_total;
    res.omitted_items = omitted_total;
    res.saved_path = saved_path;
    return res;
}

} // namespace qwen4::gw
