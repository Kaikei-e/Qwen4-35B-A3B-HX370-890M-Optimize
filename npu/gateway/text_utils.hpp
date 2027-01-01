// Original C++17 NPU Hybrid Gateway component — MIT License.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sha256.hpp"

namespace qwen4::gw {

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

inline std::string utf8_truncate_bytes(std::string_view sv, size_t max_bytes) {
    if (sv.size() <= max_bytes) return std::string(sv);
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(sv[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return std::string(sv.substr(0, cut));
}

inline std::string utf8_suffix_bytes(std::string_view sv, size_t max_bytes) {
    if (sv.size() <= max_bytes) return std::string(sv);
    size_t start = sv.size() - max_bytes;
    while (start < sv.size() && (static_cast<unsigned char>(sv[start]) & 0xC0u) == 0x80u) {
        ++start;
    }
    return std::string(sv.substr(start));
}

inline size_t utf8_char_len(unsigned char lead) {
    if ((lead & 0x80u) == 0x00u) return 1;
    if ((lead & 0xE0u) == 0xC0u) return 2;
    if ((lead & 0xF0u) == 0xE0u) return 3;
    if ((lead & 0xF8u) == 0xF0u) return 4;
    return 1;
}

inline std::string utf8_suffix_codepoints(std::string_view sv, size_t max_cps) {
    if (max_cps == 0 || sv.empty()) return {};
    std::vector<size_t> starts;
    starts.reserve(sv.size() / 2 + 1);
    size_t i = 0;
    while (i < sv.size()) {
        starts.push_back(i);
        const size_t step = utf8_char_len(static_cast<unsigned char>(sv[i]));
        i = (i + step <= sv.size()) ? (i + step) : sv.size();
    }
    if (starts.size() <= max_cps) return std::string(sv);
    return std::string(sv.substr(starts[starts.size() - max_cps]));
}

inline std::string utf8_truncate_codepoints(std::string_view sv, size_t max_cps) {
    if (max_cps == 0 || sv.empty()) return {};
    size_t i = 0;
    size_t cps = 0;
    while (i < sv.size() && cps < max_cps) {
        const size_t step = utf8_char_len(static_cast<unsigned char>(sv[i]));
        i = (i + step <= sv.size()) ? (i + step) : sv.size();
        ++cps;
    }
    return std::string(sv.substr(0, i));
}

// Conservative token estimate:
//   ASCII bytes: ~4 chars / token
//   Non-ASCII Unicode codepoints: ~1.5 chars / token
inline size_t estimate_tokens(std::string_view sv) {
    size_t ascii_chars = 0;
    size_t non_ascii_cps = 0;
    size_t i = 0;
    while (i < sv.size()) {
        const unsigned char b = static_cast<unsigned char>(sv[i]);
        if (b < 0x80u) {
            ++ascii_chars;
            ++i;
        } else {
            const size_t step = utf8_char_len(b);
            i = (i + step <= sv.size()) ? (i + step) : sv.size();
            ++non_ascii_cps;
        }
    }
    const double est = static_cast<double>(ascii_chars) / 4.0 +
                       static_cast<double>(non_ascii_cps) / 1.5;
    return static_cast<size_t>(std::ceil(est));
}

// Return suffix of sv whose estimated token count is <= max_tokens (UTF-8 safe).
inline std::string utf8_suffix_est_tokens(std::string_view sv, size_t max_tokens) {
    if (sv.empty() || max_tokens == 0) return {};
    if (estimate_tokens(sv) <= max_tokens) return std::string(sv);
    std::vector<size_t> starts;
    starts.reserve(sv.size() / 2 + 1);
    size_t i = 0;
    while (i < sv.size()) {
        starts.push_back(i);
        const size_t step = utf8_char_len(static_cast<unsigned char>(sv[i]));
        i = (i + step <= sv.size()) ? (i + step) : sv.size();
    }
    double tok_acc = 0.0;
    size_t cut_idx = starts.size();
    for (size_t k = starts.size(); k-- > 0;) {
        const unsigned char b = static_cast<unsigned char>(sv[starts[k]]);
        tok_acc += (b < 0x80u) ? 0.25 : (1.0 / 1.5);
        if (tok_acc > static_cast<double>(max_tokens)) break;
        cut_idx = k;
    }
    if (cut_idx >= starts.size()) return {};
    return std::string(sv.substr(starts[cut_idx]));
}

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

inline std::string strip_line_ending(std::string_view line) {
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
        line.remove_suffix(1);
    }
    return std::string(line);
}

inline size_t count_lines(std::string_view text) {
    if (text.empty()) return 0;
    size_t lines = 0;
    for (char c : text) {
        if (c == '\n') ++lines;
    }
    if (text.back() != '\n') ++lines;
    return lines;
}

// Safe filesystem identifier sanitizer (prevents path traversal completely).
inline std::string sanitize_id(std::string_view raw, std::string_view fallback = "unknown") {
    if (raw.empty()) return std::string(fallback);
    std::string out;
    out.reserve(std::min<size_t>(raw.size(), 96));
    bool altered = false;
    for (unsigned char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
            if (out.size() < 80) out.push_back(static_cast<char>(c));
            else altered = true;
        } else {
            if (out.size() < 80) out.push_back('_');
            altered = true;
        }
    }
    // Reject dot-segments and collapse ".." sequences.
    while (out.find("..") != std::string::npos) {
        const size_t p = out.find("..");
        out.replace(p, 2, "__");
        altered = true;
    }
    while (!out.empty() && (out.front() == '.' || out.front() == '-')) {
        out[0] = '_';
        altered = true;
    }
    if (out.empty()) {
        out.assign(fallback);
        altered = true;
    }
    if (altered) {
        const std::string h = qwen4::npu::Sha256::hex(raw);
        out += "_" + h.substr(0, 12);
    }
    return out;
}

// Normalize a line to its structural template signature by collapsing variable
// digits and long hex runs into single '#' placeholders.
inline std::string normalize_line_template(std::string_view line) {
    std::string out;
    out.reserve(line.size());
    bool in_num = false;
    size_t i = 0;
    while (i < line.size()) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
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
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
}

// Extract numeric values from a line for deterministic template outlier detection.
inline std::vector<double> extract_line_numbers(std::string_view line) {
    std::vector<double> nums;
    size_t i = 0;
    while (i < line.size()) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (c == '0' && i + 2 < line.size() && (line[i + 1] == 'x' || line[i + 1] == 'X')) {
            size_t j = i + 2;
            while (j < line.size() && std::isxdigit(static_cast<unsigned char>(line[j]))) ++j;
            if (j > i + 2) {
                nums.push_back(static_cast<double>(std::strtoull(std::string(line.substr(i + 2, j - i - 2)).c_str(), nullptr, 16)));
                i = j;
                continue;
            }
        }
        if (c >= '0' && c <= '9') {
            size_t j = i;
            bool saw_dot = false;
            while (j < line.size()) {
                const unsigned char cj = static_cast<unsigned char>(line[j]);
                if (cj >= '0' && cj <= '9') ++j;
                else if (cj == '.' && !saw_dot && j + 1 < line.size() &&
                         line[j + 1] >= '0' && line[j + 1] <= '9') { saw_dot = true; ++j; }
                else break;
            }
            nums.push_back(std::strtod(std::string(line.substr(i, j - i)).c_str(), nullptr));
            i = j;
            continue;
        }
        ++i;
    }
    return nums;
}

// Compute indices of numeric-outlier lines among a group sharing the same template.
// Catches both Tukey/ratio spikes (e.g. latency_ms=9842 vs 12) and constant-field flips
// (e.g. status=500 vs 200), without falsely flagging sequential IDs (1..N) or small jitter.
inline std::vector<size_t> find_template_numeric_outliers(
    const std::vector<std::pair<size_t, std::vector<double>>>& rows,
    size_t max_outliers = 2) {
    if (rows.size() < 4 || max_outliers == 0) return {};
    const size_t n_slots = rows[0].second.size();
    if (n_slots == 0) return {};
    // Only compare rows with identical numeric arity.
    struct Scored { double score; size_t line_idx; };
    std::vector<Scored> scored;
    std::vector<double> vals;
    vals.reserve(rows.size());

    for (size_t s = 0; s < n_slots; ++s) {
        vals.clear();
        for (const auto& r : rows) {
            if (r.second.size() == n_slots) vals.push_back(r.second[s]);
        }
        if (vals.size() < 4) continue;
        std::sort(vals.begin(), vals.end());
        const size_t m = vals.size();
        const double p25 = vals[m / 4];
        const double med = vals[m / 2];
        const double p75 = vals[(m * 3) / 4];
        const double iqr = p75 - p25;

        // Detect monotonic non-decreasing slots (e.g. timestamp minute rollovers :20 -> :21).
        bool monotonic_nondec = true;
        double prev_seq = 0.0;
        bool saw_first = false;
        size_t non_med_cnt = 0;
        for (const auto& r : rows) {
            if (r.second.size() != n_slots) continue;
            const double v = r.second[s];
            if (saw_first && v < prev_seq) monotonic_nondec = false;
            prev_seq = v;
            saw_first = true;
            if (v != med) ++non_med_cnt;
        }

        double best_score = 0.0;
        size_t best_idx = 0;
        bool found = false;
        for (const auto& r : rows) {
            if (r.second.size() != n_slots) continue;
            const double v = r.second[s];
            const double dev = std::abs(v - med);
            bool is_out = false;
            double sc = 0.0;
            if (iqr == 0.0) {
                // Constant field flipped (e.g. status=200 -> 500, worker=0 -> 1).
                // Ignore monotonic rollovers (e.g. timestamp minutes) and non-rare values.
                if (!monotonic_nondec && v != med &&
                    non_med_cnt <= std::max<size_t>(2, m / 10)) {
                    is_out = true;
                    sc = 100.0 + dev;
                }
            } else {
                const double up = p75 + std::max(3.0 * iqr, 10.0);
                const double lo = p25 - std::max(3.0 * iqr, 10.0);
                if (v > up && (med <= 0.0 || v >= med * 3.0 || (v - p75) > 5.0 * iqr)) {
                    is_out = true;
                    sc = (v - p75) / iqr;
                } else if (v < lo && (med > 0.0 && v * 3.0 <= med && (p25 - v) > 5.0 * iqr)) {
                    is_out = true;
                    sc = (p25 - v) / iqr;
                }
            }
            if (is_out && sc > best_score) {
                best_score = sc;
                best_idx = r.first;
                found = true;
            }
        }
        if (found) scored.push_back(Scored{best_score, best_idx});
    }

    std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        return a.score > b.score;
    });
    std::vector<size_t> out;
    for (const auto& sc : scored) {
        if (out.size() >= max_outliers) break;
        if (std::find(out.begin(), out.end(), sc.line_idx) == out.end()) {
            out.push_back(sc.line_idx);
        }
    }
    return out;
}

struct BlockTemplateSummary {
    std::string best_tpl = "空行・定型出力";
    size_t best_cnt = 0;
    size_t total_nonempty = 0;
    bool has_num_outlier = false;
    bool is_strict_uniform() const {
        return total_nonempty > 0 && best_cnt == total_nonempty && !has_num_outlier;
    }
};

// Compute deterministic template-uniformity summary for honest T2 stubs.
inline BlockTemplateSummary summarize_block_template_info(const std::vector<std::string>& lines,
                                                          size_t start_line, size_t end_line) {
    BlockTemplateSummary res;
    std::unordered_map<std::string, size_t> freq;
    std::unordered_map<std::string, std::vector<std::pair<size_t, std::vector<double>>>> nums_by_tpl;
    std::string best_tpl;
    for (size_t i = start_line; i < end_line && i < lines.size(); ++i) {
        std::string tpl = trim_ws(normalize_line_template(lines[i]));
        if (tpl.empty()) continue;
        ++res.total_nonempty;
        const size_t c = ++freq[tpl];
        if (c > res.best_cnt) {
            res.best_cnt = c;
            best_tpl = tpl;
        }
        nums_by_tpl[tpl].emplace_back(i, extract_line_numbers(lines[i]));
    }
    if (res.total_nonempty == 0) {
        res.best_tpl = "空行・定型出力";
        return res;
    }
    if (res.best_cnt == res.total_nonempty) {
        auto it = nums_by_tpl.find(best_tpl);
        if (it != nums_by_tpl.end()) {
            res.has_num_outlier = !find_template_numeric_outliers(it->second, 1).empty();
        }
    }
    for (char& c : best_tpl) {
        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
        if (c == '[' || c == ']') c = '_';
    }
    if (best_tpl.size() > 72) {
        best_tpl = utf8_truncate_bytes(best_tpl, 69) + "...";
    }
    res.best_tpl = std::move(best_tpl);
    return res;
}

// Sanitize a short single-line summary for T2 stub bracket text.
inline std::string summarize_block_template(const std::vector<std::string>& lines,
                                            size_t start_line, size_t end_line) {
    return summarize_block_template_info(lines, start_line, end_line).best_tpl;
}

inline bool is_unified_diff(std::string_view text) {
    if (text.find("diff --git ") != std::string_view::npos) return true;
    if (text.rfind("--- ", 0) == 0 && text.find("\n+++ ") != std::string_view::npos &&
        text.find("\n@@ ") != std::string_view::npos) return true;
    if (text.rfind("@@ ", 0) == 0 || text.find("\n@@ -") != std::string_view::npos) return true;
    return false;
}

inline bool is_read_file_tool(std::string_view tool_name) {
    const std::string ln = to_lower_ascii(tool_name);
    return ln == "read_file" || ln == "view_file" || ln == "read" || ln == "cat_file";
}

// Tools that return instructions, skill definitions, or tool schemas must never be shortened or diffed.
inline bool is_protected_instruction_tool(std::string_view tool_name) {
    std::string ln = to_lower_ascii(trim_ws(tool_name));
    if (const size_t sep = ln.find_last_of(".:/"); sep != std::string::npos) {
        ln.erase(0, sep + 1);
    }
    return ln == "skill_view" || ln == "tool_describe" ||
           ln == "skills_list" || ln == "skill_manage";
}

struct UntrustedEnvelope {
    bool wrapped = false;
    std::string prefix;
    std::string inner;
    std::string suffix;
};

// Separates an outer <untrusted_tool_result ...> wrapper and advisory preamble from its inner payload
// so pruning operates only on the payload while keeping the boundary tags intact.
inline UntrustedEnvelope unwrap_untrusted_tool_result(std::string_view raw) {
    UntrustedEnvelope out;
    size_t lead = 0;
    while (lead < raw.size() && (raw[lead] == ' ' || raw[lead] == '\t' || raw[lead] == '\r' || raw[lead] == '\n')) {
        ++lead;
    }
    constexpr std::string_view kOpen = "<untrusted_tool_result";
    constexpr std::string_view kClose = "</untrusted_tool_result>";
    if (raw.substr(lead).rfind(kOpen, 0) != 0) {
        out.inner.assign(raw);
        return out;
    }
    const size_t gt = raw.find('>', lead + kOpen.size());
    if (gt == std::string_view::npos) {
        out.inner.assign(raw);
        return out;
    }
    size_t body_start = gt + 1;
    if (body_start < raw.size() && raw[body_start] == '\r') ++body_start;
    if (body_start < raw.size() && raw[body_start] == '\n') ++body_start;

    size_t tail = raw.size();
    while (tail > body_start && (raw[tail - 1] == ' ' || raw[tail - 1] == '\t' || raw[tail - 1] == '\r' || raw[tail - 1] == '\n')) {
        --tail;
    }
    if (tail < body_start + kClose.size() || raw.substr(tail - kClose.size(), kClose.size()) != kClose) {
        out.inner.assign(raw);
        return out;
    }
    size_t body_end = tail - kClose.size();
    if (body_end > body_start && raw[body_end - 1] == '\n') --body_end;
    if (body_end > body_start && raw[body_end - 1] == '\r') --body_end;

    const std::string_view mid = raw.substr(body_start, body_end - body_start);
    size_t split = 0;
    if (!mid.empty() && mid[0] == '{') {
        split = 0;
    } else if (const size_t nl_brace = mid.find("\n{"); nl_brace != std::string_view::npos) {
        split = nl_brace + 1;
    } else if (const size_t blank = mid.find("\n\n"); blank != std::string_view::npos && blank < 600 && blank + 2 < mid.size()) {
        split = blank + 2;
    }

    out.wrapped = true;
    out.prefix.assign(raw.substr(0, body_start + split));
    out.inner.assign(mid.substr(split));
    out.suffix.assign(raw.substr(body_end));
    return out;
}

inline size_t count_utf8_codepoints(std::string_view sv) {
    size_t cps = 0;
    size_t i = 0;
    while (i < sv.size()) {
        const size_t step = utf8_char_len(static_cast<unsigned char>(sv[i]));
        i = (i + step <= sv.size()) ? (i + step) : sv.size();
        ++cps;
    }
    return cps;
}

// Wraps lines exceeding max_cp Unicode codepoints into shorter UTF-8-safe lines so line-oriented
// pruning and read_file line-length caps both work safely. Lines <= max_cp are kept verbatim.
inline std::string wrap_long_lines_utf8(std::string_view text,
                                        size_t max_cp = 1800,
                                        size_t soft_cp = 320,
                                        bool* out_did_wrap = nullptr) {
    if (out_did_wrap) *out_did_wrap = false;
    if (text.empty() || max_cp == 0) return std::string(text);
    if (soft_cp == 0 || soft_cp > max_cp) soft_cp = max_cp;

    auto is_break_punct = [](std::string_view ch) -> bool {
        if (ch.size() == 1) {
            const char c = ch[0];
            return c == '.' || c == '!' || c == '?' || c == ',' || c == ';' || c == ':' || c == ' ' || c == '\t';
        }
        return ch == "。" || ch == "！" || ch == "？" || ch == "、" || ch == "，" || ch == "；" || ch == "：";
    };

    std::string out;
    out.reserve(text.size() + 64);
    bool did_wrap = false;
    const auto lines = split_lines_preserve(text);
    for (const auto& line : lines) {
        std::string_view body = line;
        std::string_view eol;
        if (!body.empty() && body.back() == '\n') {
            eol = (body.size() >= 2 && body[body.size() - 2] == '\r')
                      ? body.substr(body.size() - 2)
                      : body.substr(body.size() - 1);
            body.remove_suffix(eol.size());
        }
        if (count_utf8_codepoints(body) <= max_cp) {
            out.append(line);
            continue;
        }
        did_wrap = true;
        size_t pos = 0;
        while (pos < body.size()) {
            size_t cur = pos;
            size_t cps = 0;
            size_t best_break = 0;
            size_t limit_end = pos;
            while (cur < body.size() && cps < max_cp) {
                const size_t step = utf8_char_len(static_cast<unsigned char>(body[cur]));
                const size_t next = (cur + step <= body.size()) ? (cur + step) : body.size();
                ++cps;
                const std::string_view ch = body.substr(cur, next - cur);
                if (cps >= soft_cp / 2 && cps <= soft_cp && is_break_punct(ch)) {
                    best_break = next;
                }
                if (cps == soft_cp) {
                    limit_end = next;
                    if (best_break > pos) break;
                }
                if (cps > soft_cp && is_break_punct(ch)) {
                    best_break = next;
                    break;
                }
                cur = next;
                limit_end = next;
            }
            if (cur >= body.size()) {
                out.append(body.substr(pos));
                break;
            }
            const size_t cut = (best_break > pos) ? best_break : limit_end;
            out.append(body.substr(pos, cut - pos));
            if (cut < body.size()) out.push_back('\n');
            pos = cut;
        }
        out.append(eol);
    }
    if (out_did_wrap) *out_did_wrap = did_wrap;
    return out;
}

inline std::string classify_language(std::string_view text) {
    size_t non_ascii_bytes = 0;
    size_t total_bytes = 0;
    // Sample up to first 4096 bytes for fast deterministic classification.
    const size_t lim = std::min<size_t>(text.size(), 4096);
    for (size_t i = 0; i < lim; ++i) {
        const unsigned char b = static_cast<unsigned char>(text[i]);
        ++total_bytes;
        if (b >= 0x80u) ++non_ascii_bytes;
    }
    if (total_bytes > 0 && non_ascii_bytes * 20 >= total_bytes) return "ja";
    return "en";
}

inline std::string classify_tool_type(std::string_view tool_name, std::string_view tool_args) {
    const std::string ln = to_lower_ascii(tool_name);
    const std::string la = to_lower_ascii(tool_args);
    if (is_read_file_tool(ln)) return "read_file";
    if (ln.find("search") != std::string::npos || ln.find("grep") != std::string::npos ||
        ln.find("find") != std::string::npos || ln.find("web_") != std::string::npos) {
        return "search";
    }
    if (ln == "terminal" || ln == "bash" || ln == "shell" || ln == "exec" || ln == "run_command") {
        if (la.find("pytest") != std::string::npos || la.find("go test") != std::string::npos ||
            la.find("cargo test") != std::string::npos || la.find("npm test") != std::string::npos ||
            la.find("ctest") != std::string::npos || la.find("unittest") != std::string::npos) {
            return "test";
        }
        return "terminal";
    }
    if (ln.find("test") != std::string::npos) return "test";
    if (ln.find("log") != std::string::npos) return "log";
    return ln.empty() ? "other" : ln;
}

// Extract informative UTF-8 terms for T3 dynamic anchor matching.
// Collects:
//   - ASCII identifiers / filenames / error codes (>= 2 chars, excluding common stopwords)
//   - Japanese contiguous runs of Katakana/Kanji/Hiragana-stripped tokens (>= 2 chars, non-stopwords)
inline std::vector<std::string> extract_anchor_terms(std::string_view anchor) {
    static const std::unordered_set<std::string> kAsciiStop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "will", "would", "should", "could",
        "into", "about", "check", "look", "need", "want", "find", "make", "get", "let",
        "now", "then", "than", "here", "there", "what", "which", "when", "where", "why",
        "how", "all", "any", "some", "one", "two", "out", "use", "using", "also", "just",
        "more", "only", "very", "been", "being", "does", "did", "done", "see", "next",
        "true", "false", "null", "none", "cmd", "command", "path", "file", "line", "text",
        "content", "args", "tool", "call", "result", "output", "offset", "limit"
    };
    static const std::unordered_set<std::string> kJaStop = {
        "これ", "それ", "あれ", "この", "その", "あの", "こと", "もの", "ため", "よう",
        "ので", "から", "まで", "より", "など", "について", "確認", "必要", "次", "現在",
        "いま", "今", "まず", "では", "する", "した", "して", "ある", "いる", "なる", "ない",
        "れる", "られる", "です", "ます", "ので", "のに", "だけ", "ほど", "くらい", "はず"
    };

    std::vector<std::string> terms;
    std::unordered_set<std::string> seen;
    auto push_term = [&](std::string t, bool is_ascii) {
        if (is_ascii) {
            t = to_lower_ascii(t);
            if (t.size() < 2) return;
            if (kAsciiStop.count(t)) return;
            bool all_digits = true;
            for (unsigned char c : t) if (!std::isdigit(c)) { all_digits = false; break; }
            if (all_digits && t.size() < 3) return;
        } else {
            // Count Unicode codepoints.
            size_t cps = 0;
            size_t p = 0;
            while (p < t.size()) { p += utf8_char_len(static_cast<unsigned char>(t[p])); ++cps; }
            if (cps < 2) return;
            if (kJaStop.count(t)) return;
        }
        if (seen.insert(t).second) {
            terms.push_back(std::move(t));
        }
    };

    auto decode_cp = [](std::string_view sv, size_t pos, uint32_t& cp, size_t& len) -> bool {
        if (pos >= sv.size()) return false;
        const unsigned char b0 = static_cast<unsigned char>(sv[pos]);
        if (b0 < 0x80u) { cp = b0; len = 1; return true; }
        if ((b0 & 0xE0u) == 0xC0u && pos + 1 < sv.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(sv[pos + 1]) & 0x3Fu);
            len = 2; return true;
        }
        if ((b0 & 0xF0u) == 0xE0u && pos + 2 < sv.size()) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(sv[pos + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(sv[pos + 2]) & 0x3Fu);
            len = 3; return true;
        }
        if ((b0 & 0xF8u) == 0xF0u && pos + 3 < sv.size()) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(sv[pos + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(sv[pos + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(sv[pos + 3]) & 0x3Fu);
            len = 4; return true;
        }
        cp = b0; len = 1; return true;
    };

    auto is_ascii_ident = [](uint32_t cp) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
               (cp >= '0' && cp <= '9') || cp == '_' || cp == '.' || cp == '-' || cp == '/';
    };
    auto is_kanji = [](uint32_t cp) { return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu); };
    auto is_kata  = [](uint32_t cp) { return (cp >= 0x30A0u && cp <= 0x30FFu) || cp == 0x30FCu; };

    std::string cur_ascii;
    std::string cur_kanji;
    std::string cur_kata;
    std::string cur_cjk; // contiguous Kanji+Katakana compound (e.g. "認証エラー", "接続タイムアウト")

    auto flush_ascii = [&]() {
        if (!cur_ascii.empty()) {
            // Trim leading/trailing punctuation.
            while (!cur_ascii.empty() && (cur_ascii.front() == '.' || cur_ascii.front() == '-' || cur_ascii.front() == '/'))
                cur_ascii.erase(cur_ascii.begin());
            while (!cur_ascii.empty() && (cur_ascii.back() == '.' || cur_ascii.back() == '-' || cur_ascii.back() == '/'))
                cur_ascii.pop_back();
            if (!cur_ascii.empty()) {
                push_term(cur_ascii, true);
                // Also extract basename after '/' and dot-separated parts for richer recall.
                const size_t sl = cur_ascii.rfind('/');
                if (sl != std::string::npos && sl + 1 < cur_ascii.size()) {
                    push_term(cur_ascii.substr(sl + 1), true);
                }
            }
            cur_ascii.clear();
        }
    };
    auto flush_kanji = [&]() {
        if (!cur_kanji.empty()) { push_term(cur_kanji, false); cur_kanji.clear(); }
    };
    auto flush_kata = [&]() {
        if (!cur_kata.empty()) { push_term(cur_kata, false); cur_kata.clear(); }
    };
    auto flush_cjk = [&]() {
        flush_kanji();
        flush_kata();
        if (!cur_cjk.empty()) { push_term(cur_cjk, false); cur_cjk.clear(); }
    };

    size_t i = 0;
    while (i < anchor.size()) {
        uint32_t cp = 0;
        size_t len = 1;
        decode_cp(anchor, i, cp, len);
        if (is_ascii_ident(cp)) {
            flush_cjk();
            cur_ascii.append(anchor.data() + i, len);
        } else if (is_kanji(cp)) {
            flush_ascii(); flush_kata();
            cur_kanji.append(anchor.data() + i, len);
            cur_cjk.append(anchor.data() + i, len);
        } else if (is_kata(cp)) {
            flush_ascii(); flush_kanji();
            cur_kata.append(anchor.data() + i, len);
            cur_cjk.append(anchor.data() + i, len);
        } else {
            flush_ascii(); flush_cjk();
        }
        i += len;
    }
    flush_ascii(); flush_cjk();

    // Cap to avoid degenerate huge anchors.
    if (terms.size() > 64) terms.resize(64);
    return terms;
}

inline size_t score_term_matches(std::string_view text, const std::vector<std::string>& terms) {
    if (terms.empty() || text.empty()) return 0;
    const std::string lowered = to_lower_ascii(text);
    size_t score = 0;
    for (const auto& t : terms) {
        if (lowered.find(t) != std::string::npos) {
            // Weight longer/more specific identifiers slightly higher (capped at 3).
            score += (t.size() >= 6) ? 2 : 1;
        }
    }
    return score;
}

inline double clamp_prob(double p) {
    if (!std::isfinite(p)) return 0.5;
    if (p < 1e-4) return 1e-4;
    if (p > 1.0 - 1e-4) return 1.0 - 1e-4;
    return p;
}

inline double logit(double p) {
    const double c = clamp_prob(p);
    return std::log(c / (1.0 - c));
}

inline double sigmoid(double x) {
    if (x >= 20.0) return 1.0 - 1e-9;
    if (x <= -20.0) return 1e-9;
    return 1.0 / (1.0 + std::exp(-x));
}

// Extract <think>...</think> last block content if present in plain text.
inline std::string extract_think_tag_content(std::string_view text) {
    const size_t open = text.rfind("<think>");
    if (open == std::string_view::npos) return {};
    const size_t body_start = open + 7;
    const size_t close = text.find("</think>", body_start);
    if (close == std::string_view::npos) {
        return std::string(text.substr(body_start));
    }
    return std::string(text.substr(body_start, close - body_start));
}

// Current UTC ISO-8601 timestamp string.
inline std::string now_iso8601_utc() {
    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tmv{};
    gmtime_r(&ts.tv_sec, &tmv);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03ldZ",
                  tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                  tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
                  static_cast<long>(ts.tv_nsec / 1000000L));
    return buf;
}

} // namespace qwen4::gw
