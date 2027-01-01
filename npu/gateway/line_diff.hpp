// Original C++17 NPU Hybrid Gateway component — MIT License.
// Stage T1: when a command is run again, send only the lines that changed.
//
// The edit script uses the greedy O(ND) method published in E. W. Myers, "An O(ND) Difference
// Algorithm and Its Variations", Algorithmica 1 (1986). Written from the description of the
// method; no code from git, diffutils, or any other diff implementation is used.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mini_json.hpp"
#include "text_utils.hpp"

namespace qwen4::gw {

// Markers that identify text this gateway has already shortened.
inline constexpr std::string_view kDiffMarkerPrefix = "[前回と同じコマンドの結果です。前回: ";
inline constexpr std::string_view kStubMarkerPrefix = "[省略 ";

inline bool is_diff_output(std::string_view text) {
    return text.find(kDiffMarkerPrefix) != std::string_view::npos;
}

inline bool is_stub_output(std::string_view text) {
    return text.find(kStubMarkerPrefix) != std::string_view::npos &&
           text.find(" 行目。内容: ") != std::string_view::npos;
}

inline bool is_npu_pruned_output(std::string_view text) {
    return text.find("[... pruned ") != std::string_view::npos &&
           text.find(" by NPU d1 ...]") != std::string_view::npos;
}

inline bool is_shortened_output(std::string_view text) {
    return is_diff_output(text) || is_stub_output(text) || is_npu_pruned_output(text);
}

// Key that is equal for two calls of the same tool on the same target.
inline std::string normalize_tool_target(std::string_view tool_name, std::string_view args_json) {
    namespace json = qwen4::npu::json;
    const std::string tool = to_lower_ascii(tool_name);
    json::Value args;
    std::string err;
    if (!json::parse(args_json, args, err) || !args.is_object()) {
        return tool + "|" + trim_ws(args_json);
    }
    // Every argument counts: two searches that differ only in a filter are different calls.
    return tool + "|" + json::dump(args);
}

// Half-open ranges of 0-based line numbers: a[old_begin, old_end) was replaced by b[new_begin, new_end).
struct Hunk {
    size_t old_begin = 0;
    size_t old_end = 0;
    size_t new_begin = 0;
    size_t new_end = 0;
};

// Shortest list of hunks that turns a into b. When more than max_edits line edits would be
// needed, the whole differing middle is returned as one hunk.
inline std::vector<Hunk> diff_lines(const std::vector<std::string>& a,
                                    const std::vector<std::string>& b,
                                    size_t max_edits = 512) {
    // Equal ends never belong to a hunk.
    size_t head = 0;
    while (head < a.size() && head < b.size() && a[head] == b[head]) ++head;
    size_t a_end = a.size();
    size_t b_end = b.size();
    while (a_end > head && b_end > head && a[a_end - 1] == b[b_end - 1]) { --a_end; --b_end; }
    if (a_end == head && b_end == head) return {};
    const std::vector<Hunk> whole_middle{Hunk{head, a_end, head, b_end}};
    if (a_end == head || b_end == head) return whole_middle;

    // Compare small integers instead of strings.
    std::unordered_map<std::string_view, int> ids;
    auto intern = [&](const std::vector<std::string>& lines, size_t end) {
        std::vector<int> out;
        out.reserve(end - head);
        for (size_t i = head; i < end; ++i) {
            out.push_back(ids.emplace(lines[i], static_cast<int>(ids.size())).first->second);
        }
        return out;
    };
    const std::vector<int> olds = intern(a, a_end);
    const std::vector<int> news = intern(b, b_end);
    const int n = static_cast<int>(olds.size());
    const int m = static_cast<int>(news.size());

    // reach[e][ins] is the furthest old line reachable with e edits of which `ins` are insertions,
    // or -1. The matching new line is always old - (e - ins) + ins.
    constexpr int kNone = -1;
    std::vector<std::vector<int>> reach;
    auto new_line = [](int old_line, int edits, int ins) { return old_line - edits + 2 * ins; };
    // Old line after the e-th edit, before following equal lines; second is true for an insertion.
    auto best_step = [&](int e, int ins) -> std::pair<int, bool> {
        int by_delete = kNone;
        int by_insert = kNone;
        if (ins < e) {
            const int from = reach[static_cast<size_t>(e - 1)][static_cast<size_t>(ins)];
            if (from != kNone && from < n) by_delete = from + 1;
        }
        if (ins > 0) {
            const int from = reach[static_cast<size_t>(e - 1)][static_cast<size_t>(ins - 1)];
            if (from != kNone && new_line(from, e - 1, ins - 1) < m) by_insert = from;
        }
        return {std::max(by_delete, by_insert), by_insert >= by_delete};
    };

    const int limit = static_cast<int>(std::min<size_t>(max_edits, static_cast<size_t>(n) + static_cast<size_t>(m)));
    int edits = -1;
    int insertions = -1;
    for (int e = 0; e <= limit && edits < 0; ++e) {
        reach.emplace_back(static_cast<size_t>(e) + 1, kNone);
        for (int ins = 0; ins <= e; ++ins) {
            int o = (e == 0) ? 0 : best_step(e, ins).first;
            if (o == kNone) continue;
            int w = new_line(o, e, ins);
            while (o < n && w < m && olds[static_cast<size_t>(o)] == news[static_cast<size_t>(w)]) { ++o; ++w; }
            reach.back()[static_cast<size_t>(ins)] = o;
            if (o == n && w == m) { edits = e; insertions = ins; break; }
        }
    }
    if (edits < 0) return whole_middle;

    // Walk back from the end, collecting one single-line hunk per edit.
    std::vector<Hunk> steps;
    for (int e = edits, ins = insertions; e > 0; --e) {
        const auto [o, inserted] = best_step(e, ins);
        const size_t old_at = head + static_cast<size_t>(o);
        const size_t new_at = head + static_cast<size_t>(new_line(o, e, ins));
        if (inserted) {
            steps.push_back(Hunk{old_at, old_at, new_at - 1, new_at});
            --ins;
        } else {
            steps.push_back(Hunk{old_at - 1, old_at, new_at, new_at});
        }
    }

    // Join edits that touch each other.
    std::vector<Hunk> hunks;
    for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
        if (!hunks.empty() && hunks.back().old_end == it->old_begin && hunks.back().new_end == it->new_begin) {
            hunks.back().old_end = it->old_end;
            hunks.back().new_end = it->new_end;
        } else {
            hunks.push_back(*it);
        }
    }
    return hunks;
}

struct DiffBuildResult {
    bool usable = false; // true when the diff is at most max_ratio of the full output
    std::string text;
    size_t unchanged_lines = 0;
    size_t total_lines = 0;
    double ratio = 1.0;
};

// Text sent to the model in place of cur_raw. prev_call_id must still be in the conversation in full.
inline DiffBuildResult build_line_diff(std::string_view prev_call_id,
                                       std::string_view prev_raw,
                                       std::string_view cur_raw,
                                       std::string_view cur_raw_path,
                                       double max_ratio = 0.40) {
    DiffBuildResult res;
    if (cur_raw.empty() || cur_raw_path.empty()) return res;

    auto lines_of = [](std::string_view text) {
        auto lines = split_lines_preserve(text);
        for (auto& line : lines) line = strip_line_ending(line);
        return lines;
    };
    const auto a = lines_of(prev_raw);
    const auto b = lines_of(cur_raw);
    res.total_lines = b.size();
    constexpr size_t kMaxLines = 8000; // keeps the added latency bounded
    if (prev_raw != cur_raw && (a.size() > kMaxLines || b.size() > kMaxLines)) return res;

    std::string body;
    size_t added = 0;
    if (prev_raw == cur_raw) {
        body = "（変更なし）\n";
    } else {
        // Ranges are shown 1-based and inclusive; an empty range ends one before it starts.
        auto range = [](size_t begin, size_t end) {
            return std::to_string(begin + 1) + "-" + std::to_string(end);
        };
        for (const Hunk& h : diff_lines(a, b)) {
            body += "@@ 前回 " + range(h.old_begin, h.old_end) + " 行目 → 今回 " +
                    range(h.new_begin, h.new_end) + " 行目\n";
            for (size_t i = h.old_begin; i < h.old_end; ++i) body += "-" + a[i] + "\n";
            for (size_t i = h.new_begin; i < h.new_end; ++i) body += "+" + b[i] + "\n";
            added += h.new_end - h.new_begin;
        }
    }
    res.unchanged_lines = b.size() - added;

    std::string out(kDiffMarkerPrefix);
    out += std::string(prev_call_id) + "（この会話の中にあります）]\n";
    out += "[変わっていない行: " + std::to_string(res.unchanged_lines) + " / 全 " +
           std::to_string(b.size()) + " 行]\n";
    out += body;
    out += "[全文: " + std::string(cur_raw_path) + "]";

    res.ratio = static_cast<double>(out.size()) / static_cast<double>(cur_raw.size());
    res.usable = res.ratio <= max_ratio;
    if (res.usable) res.text = std::move(out);
    return res;
}

} // namespace qwen4::gw
