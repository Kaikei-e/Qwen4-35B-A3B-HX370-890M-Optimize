// Original C++17 NPU Hybrid Gateway component — MIT License.
// Stage T0: full copies of shortened tool outputs on disk, the in-memory cache that keeps past
// turns byte-identical, and the optional JSONL logs.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <iterator>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mini_json.hpp"
#include "sha256.hpp"
#include "text_utils.hpp"

namespace qwen4::gw {

inline std::string make_sep_key(std::string_view a, std::string_view b) {
    std::string k;
    k.reserve(a.size() + b.size() + 1);
    k.append(a);
    k.push_back('\0');
    k.append(b);
    return k;
}

inline std::string make_sep_key3(std::string_view a, std::string_view b, std::string_view c) {
    std::string k;
    k.reserve(a.size() + b.size() + c.size() + 2);
    k.append(a);
    k.push_back('\0');
    k.append(b);
    k.push_back('\0');
    k.append(c);
    return k;
}

struct SpanLog {
    size_t start_line = 0; // 1-indexed inclusive
    size_t end_line = 0;   // 1-indexed inclusive
    double prob = 1.0;     // calibrated if cal applied, else raw noul
    double raw_noul = 1.0; // uncalibrated raw d1 noul
    bool kept = true;
    bool force_keep = false;
    std::string force_reason;
};

struct OmittedRange {
    size_t start_line = 0; // 1-indexed inclusive
    size_t end_line = 0;   // 1-indexed inclusive
};

struct ToolRecord {
    std::string session_id;
    std::string tool_call_id;
    std::string tool_name;
    std::string norm_target;
    std::string raw_path;
    std::vector<std::string> raw_paths;
    std::string raw_sha256;
    std::string action; // "full" | "diff" | "pruned" | "bypass"
    std::vector<OmittedRange> omitted_ranges;
};

struct RereadInfo {
    bool is_reread = false;
    bool newly_counted = false;
    std::string prev_call_id;
    std::string raw_path;
    std::string match_kind; // "vault_path" | "same_target"
    size_t offset = 0;
    size_t limit = 0;
};

struct TelemetryEntry {
    std::string ts;
    std::string session_id;
    std::string tool_call_id;
    std::string tool_name;
    std::string tool_type;
    std::string lang;
    std::string tool_args;
    std::string raw_path;
    std::string sha256;
    size_t lines = 0;
    size_t est_tokens = 0;
    double anchor_keep_p = -1.0;
    double anchor_drop_p = -1.0;
    std::vector<SpanLog> spans;
    std::string prev_thinking_tail_200;
    std::string mode;
    std::string action; // full | diff | pruned | bypass
    RereadInfo reread_of;
};

struct ImmutableCacheEntry {
    std::string text;
    std::string action; // full | diff | pruned | bypass
    size_t span_count = 0;
    size_t kept_count = 0;
    bool was_fallback = false;
    std::string raw_path;
    std::vector<std::string> raw_paths;
    std::string raw_sha256;
    std::string diff_base_call_id;
    std::vector<OmittedRange> omitted_ranges;
};

inline std::string default_state_dir() {
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.local/state/npu-gateway";
    }
    return "/tmp/npu-gateway-state";
}

// Creates path and any missing parents with mode 0700, then sets path itself to 0700.
// Parents that already exist keep their permissions: they are not ours to change.
inline bool ensure_dir_0700(const std::string& path) {
    if (path.empty()) return false;
    for (size_t slash = path.find('/', 1); slash != std::string::npos; slash = path.find('/', slash + 1)) {
        const std::string parent = path.substr(0, slash);
        if (::mkdir(parent.c_str(), 0700) != 0 && errno != EEXIST) {
            struct stat st{};
            if (::stat(parent.c_str(), &st) != 0) return false;
        }
    }
    if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) return false;
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    return ::chmod(path.c_str(), 0700) == 0;
}

inline bool write_file_0600(const std::string& path, std::string_view data, bool append = false) {
    const int flags = O_CREAT | O_WRONLY | (append ? O_APPEND : O_TRUNC) | O_CLOEXEC | O_NOFOLLOW;
    const int fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0) return false;
    (void)::fchmod(fd, 0600);
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        written += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

class StateStore {
public:
    explicit StateStore(std::string state_dir,
                        int retention_days = 14,
                        size_t cache_max_entries = 4096,
                        size_t cache_max_bytes = 128u * 1024u * 1024u)
        : state_dir_(state_dir.empty() ? default_state_dir() : std::move(state_dir)),
          retention_days_(retention_days > 0 ? retention_days : 14),
          cache_max_entries_(cache_max_entries),
          cache_max_bytes_(cache_max_bytes) {
        (void)ensure_dir_0700(state_dir_);
        (void)ensure_dir_0700(state_dir_ + "/tool-out");
        cleanup_expired_files(true);
    }

    const std::string& state_dir() const { return state_dir_; }
    std::string telemetry_path() const { return state_dir_ + "/telemetry.jsonl"; }
    std::string watch_log_path() const { return state_dir_ + "/watch.jsonl"; }

    // Stores text as <state-dir>/tool-out/<session>/<call>_<hash>.txt (0600) and returns the path,
    // or an empty string when it could not be stored. The hash keeps a reused call ID from
    // pointing at somebody else's text.
    std::string save_raw_output(std::string_view session_id,
                                std::string_view tool_call_id,
                                std::string_view text) {
        maybe_periodic_cleanup();
        const std::string dir = state_dir_ + "/tool-out/" + sanitize_id(session_id, "default");
        if (!ensure_dir_0700(dir)) return {};
        const std::string path = dir + "/" + sanitize_id(tool_call_id, "call") + "_" +
                                 qwen4::npu::Sha256::hex(text).substr(0, 16) + ".txt";
        auto stored = [&]() {
            struct stat st{};
            return ::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
                   static_cast<size_t>(st.st_size) == text.size();
        };
        if (stored()) {
            (void)::utimensat(AT_FDCWD, path.c_str(), nullptr, AT_SYMLINK_NOFOLLOW); // still in use
            return path;
        }
        static std::atomic<uint64_t> tmp_seq{0};
        const std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(tmp_seq.fetch_add(1));
        if (!write_file_0600(tmp, text, false) || ::rename(tmp.c_str(), path.c_str()) != 0) {
            (void)::unlink(tmp.c_str());
            return {};
        }
        return path;
    }

    // Global NPU busy flag shared across pruning and T5 background watcher.
    std::atomic<bool>& npu_busy_flag() { return npu_busy_; }

    // Immutable KV cache keyed by (session_id, tool_call_id, sha256(raw)).
    static std::string make_cache_key(std::string_view session_id,
                                      std::string_view tool_call_id,
                                      std::string_view raw_sha256) {
        return make_sep_key3(session_id, tool_call_id, raw_sha256);
    }

    bool cache_get(const std::string& key, ImmutableCacheEntry& out) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(key);
        if (it == cache_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        out = it->second.entry;
        return true;
    }

    // Never overwrites an already-committed turn entry!
    void cache_put(const std::string& key, ImmutableCacheEntry entry) {
        const size_t entry_bytes = key.size() + entry.text.size();
        if (entry_bytes > cache_max_bytes_ / 2) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = cache_.find(key); it != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            return;
        }
        while (!lru_.empty() &&
               (cache_.size() >= cache_max_entries_ || cache_bytes_ + entry_bytes > cache_max_bytes_)) {
            const std::string& victim = lru_.back();
            auto vit = cache_.find(victim);
            if (vit != cache_.end()) {
                cache_bytes_ -= (vit->first.size() + vit->second.entry.text.size());
                cache_.erase(vit);
            }
            lru_.pop_back();
        }
        lru_.push_front(key);
        cache_bytes_ += entry_bytes;
        cache_.emplace(key, CacheNode{std::move(entry), lru_.begin()});
    }

    size_t cache_size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return cache_.size();
    }

    // Remembers what was sent for a tool call: the base for later diffs and re-read detection.
    void record_tool_outcome(const ToolRecord& rec, const std::string& raw_text) {
        std::lock_guard<std::mutex> lock(mu_);
        const std::string rkey = make_sep_key(rec.session_id, rec.tool_call_id);
        const bool sent_full = (rec.action == "full" || rec.action == "bypass");
        drop_record(rkey);
        record_order_.push_back(rkey);
        record_bytes_ += sent_full ? raw_text.size() : 0;
        records_by_id_[rkey] = Record{rec, sent_full ? raw_text : std::string{}, std::prev(record_order_.end())};
        if (!rec.norm_target.empty()) {
            auto& ids = session_target_history_[make_sep_key(rec.session_id, rec.norm_target)];
            if (std::find(ids.begin(), ids.end(), rec.tool_call_id) == ids.end()) ids.push_back(rec.tool_call_id);
        }
        // Forgetting a record is safe: the next repeat of that command is sent in full.
        while (record_order_.size() > 1 &&
               (record_order_.size() > cache_max_entries_ || record_bytes_ > cache_max_bytes_)) {
            drop_record(std::string(record_order_.front()));
        }
    }

    // True when call_id is still in this request, word for word as it was first sent in full.
    bool is_call_present_full(std::string_view session_id,
                              std::string_view call_id,
                              const std::unordered_map<std::string, std::string>& present_tool_msgs) const {
        std::lock_guard<std::mutex> lock(mu_);
        return full_base(session_id, call_id, present_tool_msgs) != nullptr;
    }

    // Most recent earlier call on the same target that is_call_present_full() accepts.
    bool find_valid_full_base(std::string_view session_id,
                              std::string_view norm_target,
                              std::string_view exclude_call_id,
                              const std::unordered_map<std::string, std::string>& present_tool_msgs,
                              std::string& out_prev_call_id,
                              std::string& out_prev_raw) const {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = session_target_history_.find(make_sep_key(session_id, norm_target));
        if (it == session_target_history_.end()) return false;
        for (auto id = it->second.rbegin(); id != it->second.rend(); ++id) {
            if (*id == exclude_call_id) continue;
            if (const std::string* raw = full_base(session_id, *id, present_tool_msgs)) {
                out_prev_call_id = *id;
                out_prev_raw = *raw;
                return true;
            }
        }
        return false;
    }

    // Detect if a tool call is rereading an omitted vault file or re-fetching a previously pruned target.
    // Deduplicates counting per (session_id, tool_call_id) so replaying history across turns doesn't inflate count.
    RereadInfo detect_and_count_reread(std::string_view session_id,
                                       std::string_view tool_call_id,
                                       std::string_view tool_name,
                                       std::string_view tool_args,
                                       std::string_view norm_target) {
        namespace json = qwen4::npu::json;
        RereadInfo info;
        std::lock_guard<std::mutex> lock(mu_);

        const std::string vault_marker = state_dir_ + "/tool-out/";
        std::string arg_path;
        size_t off = 0, lim = 0;
        json::Value jargs;
        std::string jerr;
        if (json::parse(tool_args, jargs, jerr) && jargs.is_object()) {
            arg_path = jargs.get_string_or("path", jargs.get_string_or("file_path"));
            if (const auto* ov = jargs.get("offset"); ov && ov->is_number() && ov->num_val > 0) {
                off = static_cast<size_t>(ov->num_val);
            }
            if (const auto* lv = jargs.get("limit"); lv && lv->is_number() && lv->num_val > 0) {
                lim = static_cast<size_t>(lv->num_val);
            }
        }

        // Case 1: direct reference to <state-dir>/tool-out/... (either in JSON path or raw args string).
        std::string matched_path;
        if (!arg_path.empty() && arg_path.find(vault_marker) != std::string::npos) {
            matched_path = arg_path;
        } else if (tool_args.find(vault_marker) != std::string_view::npos) {
            const size_t p = tool_args.find(vault_marker);
            size_t e = p;
            while (e < tool_args.size() && tool_args[e] != '"' && tool_args[e] != '\'' &&
                   tool_args[e] != ' ' && tool_args[e] != '\n' && tool_args[e] != '}') {
                ++e;
            }
            matched_path = std::string(tool_args.substr(p, e - p));
        }

        if (!matched_path.empty()) {
            info.is_reread = true;
            info.raw_path = matched_path;
            info.match_kind = "vault_path";
            info.offset = off;
            info.limit = lim;
        } else if (!norm_target.empty() && !is_read_file_tool(tool_name)) {
            // Case 2: re-running the same tool+target as a previously pruned output in this session.
            const std::string tkey = make_sep_key(session_id, norm_target);
            if (auto it = session_target_history_.find(tkey); it != session_target_history_.end()) {
                for (size_t i = it->second.size(); i-- > 0;) {
                    const std::string& cid = it->second[i];
                    if (cid == tool_call_id) continue;
                    const std::string rkey = make_sep_key(session_id, cid);
                    if (auto rit = records_by_id_.find(rkey); rit != records_by_id_.end()) {
                        if (rit->second.rec.action == "pruned") {
                            info.is_reread = true;
                            info.prev_call_id = cid;
                            info.raw_path = rit->second.rec.raw_path;
                            info.match_kind = "same_target";
                            break;
                        }
                    }
                }
            }
        }

        if (info.is_reread && !tool_call_id.empty()) {
            const std::string seen_key = make_sep_key(session_id, tool_call_id);
            if (counted_rereads_.insert(seen_key).second) {
                ++session_reread_counts_[std::string(session_id)];
                info.newly_counted = true;
            }
        }
        return info;
    }

    size_t get_reread_count(std::string_view session_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = session_reread_counts_.find(std::string(session_id));
        return (it != session_reread_counts_.end()) ? it->second : 0;
    }

    bool is_circuit_breaker_open(std::string_view session_id, size_t max_rereads = 6) const {
        return get_reread_count(session_id) > max_rereads;
    }

    void set_last_thinking_tail(std::string_view session_id, std::string_view thinking) {
        if (session_id.empty() || thinking.empty()) return;
        std::string tail = utf8_suffix_codepoints(thinking, 200);
        std::lock_guard<std::mutex> lock(mu_);
        session_last_thinking_[std::string(session_id)] = std::move(tail);
    }

    std::string get_last_thinking_tail(std::string_view session_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = session_last_thinking_.find(std::string(session_id));
        return (it != session_last_thinking_.end()) ? it->second : std::string{};
    }

    bool append_telemetry(const TelemetryEntry& e, bool dedup = false) {
        if (dedup && !e.tool_call_id.empty()) {
            std::string dkey = make_sep_key3(e.session_id, e.tool_call_id, e.sha256);
            dkey.push_back('\0');
            dkey.append(e.mode);
            std::lock_guard<std::mutex> lock(mu_);
            if (!seen_telemetry_.insert(dkey).second) return false;
        }
        namespace json = qwen4::npu::json;
        json::Value obj = json::Value::make_object();
        obj.set("ts", json::Value::make_string(e.ts.empty() ? now_iso8601_utc() : e.ts));
        obj.set("session_id", json::Value::make_string(e.session_id));
        obj.set("tool_call_id", json::Value::make_string(e.tool_call_id));
        obj.set("tool_name", json::Value::make_string(e.tool_name));
        obj.set("tool_type", json::Value::make_string(e.tool_type));
        obj.set("lang", json::Value::make_string(e.lang));
        obj.set("tool_args", json::Value::make_string(e.tool_args));
        obj.set("raw_path", json::Value::make_string(e.raw_path));
        obj.set("sha256", json::Value::make_string(e.sha256));
        obj.set("lines", json::Value::make_int(static_cast<int64_t>(e.lines)));
        obj.set("est_tokens", json::Value::make_int(static_cast<int64_t>(e.est_tokens)));
        if (e.anchor_keep_p >= 0.0) obj.set("anchor_keep_p", json::Value::make_number(e.anchor_keep_p));
        if (e.anchor_drop_p >= 0.0) obj.set("anchor_drop_p", json::Value::make_number(e.anchor_drop_p));

        json::Value spans_arr = json::Value::make_array();
        for (const auto& sp : e.spans) {
            json::Value sv = json::Value::make_object();
            sv.set("start_line", json::Value::make_int(static_cast<int64_t>(sp.start_line)));
            sv.set("end_line", json::Value::make_int(static_cast<int64_t>(sp.end_line)));
            sv.set("noul", json::Value::make_number(sp.raw_noul));
            sv.set("prob", json::Value::make_number(sp.prob));
            sv.set("kept", json::Value::make_bool(sp.kept));
            sv.set("force_keep", json::Value::make_bool(sp.force_keep));
            if (!sp.force_reason.empty()) {
                sv.set("force_reason", json::Value::make_string(sp.force_reason));
            }
            spans_arr.arr_val.push_back(std::move(sv));
        }
        obj.set("spans", std::move(spans_arr));
        obj.set("prev_thinking_tail_200", json::Value::make_string(e.prev_thinking_tail_200));
        obj.set("mode", json::Value::make_string(e.mode));
        obj.set("action", json::Value::make_string(e.action));

        if (e.reread_of.is_reread) {
            json::Value ro = json::Value::make_object();
            ro.set("prev_call_id", json::Value::make_string(e.reread_of.prev_call_id));
            ro.set("raw_path", json::Value::make_string(e.reread_of.raw_path));
            ro.set("match_kind", json::Value::make_string(e.reread_of.match_kind));
            if (e.reread_of.offset > 0) ro.set("offset", json::Value::make_int(static_cast<int64_t>(e.reread_of.offset)));
            if (e.reread_of.limit > 0) ro.set("limit", json::Value::make_int(static_cast<int64_t>(e.reread_of.limit)));
            obj.set("reread_of", std::move(ro));
        } else {
            obj.set("reread_of", json::Value::make_null());
        }

        const std::string line = json::dump(obj) + "\n";
        std::lock_guard<std::mutex> lock(log_mu_);
        return write_file_0600(telemetry_path(), line, true);
    }

    bool append_watch_log(const qwen4::npu::json::Value& obj) {
        const std::string line = qwen4::npu::json::dump(obj) + "\n";
        std::lock_guard<std::mutex> lock(log_mu_);
        return write_file_0600(watch_log_path(), line, true);
    }

    size_t cleanup_expired_files(bool force = false) {
        const auto now_sys = std::time(nullptr);
        {
            std::lock_guard<std::mutex> lock(cleanup_mu_);
            if (!force && (now_sys - last_cleanup_ts_) < 6 * 3600) {
                return 0;
            }
            last_cleanup_ts_ = now_sys;
        }
        const time_t cutoff = now_sys - static_cast<time_t>(retention_days_) * 86400;
        const std::string root = state_dir_ + "/tool-out";
        return cleanup_dir_recursive(root, cutoff, false);
    }

private:
    void maybe_periodic_cleanup() {
        (void)cleanup_expired_files(false);
    }

    static size_t cleanup_dir_recursive(const std::string& dir_path, time_t cutoff, bool remove_if_empty) {
        DIR* dir = ::opendir(dir_path.c_str());
        if (!dir) return 0;
        size_t removed = 0;
        size_t remaining = 0;
        while (struct dirent* ent = ::readdir(dir)) {
            const std::string name = ent->d_name;
            if (name == "." || name == "..") continue;
            const std::string full = dir_path + "/" + name;
            struct stat st{};
            if (::lstat(full.c_str(), &st) != 0) continue;
            if (S_ISDIR(st.st_mode)) {
                removed += cleanup_dir_recursive(full, cutoff, true);
                struct stat st2{};
                if (::lstat(full.c_str(), &st2) == 0) ++remaining;
            } else if (S_ISREG(st.st_mode)) {
                if (st.st_mtime < cutoff) {
                    if (::unlink(full.c_str()) == 0) ++removed;
                    else ++remaining;
                } else {
                    ++remaining;
                }
            } else {
                ++remaining;
            }
        }
        ::closedir(dir);
        if (remove_if_empty && remaining == 0) {
            (void)::rmdir(dir_path.c_str());
        }
        return removed;
    }

    struct CacheNode {
        ImmutableCacheEntry entry;
        std::list<std::string>::iterator lru_it;
    };

    struct Record {
        ToolRecord rec;
        std::string full_text; // empty unless the output was sent in full
        std::list<std::string>::iterator order_it;
    };

    // Both helpers expect mu_ to be held.
    const std::string* full_base(std::string_view session_id, std::string_view call_id,
                                 const std::unordered_map<std::string, std::string>& present_tool_msgs) const {
        const auto msg = present_tool_msgs.find(std::string(call_id));
        const auto rec = records_by_id_.find(make_sep_key(session_id, call_id));
        if (msg == present_tool_msgs.end() || rec == records_by_id_.end()) return nullptr;
        const std::string& full = rec->second.full_text;
        return (!full.empty() && full == msg->second) ? &full : nullptr;
    }

    void drop_record(const std::string& rkey) {
        const auto it = records_by_id_.find(rkey);
        if (it == records_by_id_.end()) return;
        record_bytes_ -= it->second.full_text.size();
        record_order_.erase(it->second.order_it);
        const auto hist = session_target_history_.find(make_sep_key(it->second.rec.session_id, it->second.rec.norm_target));
        if (hist != session_target_history_.end()) {
            auto& ids = hist->second;
            ids.erase(std::remove(ids.begin(), ids.end(), it->second.rec.tool_call_id), ids.end());
            if (ids.empty()) session_target_history_.erase(hist);
        }
        records_by_id_.erase(it);
    }

    std::string state_dir_;
    int retention_days_;
    size_t cache_max_entries_;
    size_t cache_max_bytes_;
    size_t cache_bytes_ = 0;

    mutable std::mutex mu_;
    std::list<std::string> lru_;
    std::unordered_map<std::string, CacheNode> cache_;
    std::unordered_map<std::string, Record> records_by_id_;
    std::list<std::string> record_order_; // oldest first
    size_t record_bytes_ = 0;
    std::unordered_map<std::string, std::vector<std::string>> session_target_history_;
    std::unordered_set<std::string> counted_rereads_;
    std::unordered_set<std::string> seen_telemetry_;
    std::unordered_map<std::string, size_t> session_reread_counts_;
    std::unordered_map<std::string, std::string> session_last_thinking_;
    std::atomic<bool> npu_busy_{false};

    std::mutex log_mu_;
    std::mutex cleanup_mu_;
    time_t last_cleanup_ts_ = 0;
};

} // namespace qwen4::gw
