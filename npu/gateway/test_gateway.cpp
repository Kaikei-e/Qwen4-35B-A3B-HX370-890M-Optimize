// Original C++17 NPU Hybrid Gateway component — MIT License.
#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utime.h>
#include <vector>

#include "line_diff.hpp"
#include "http_client.hpp"
#include "mini_json.hpp"
#include "pruner.hpp"
#include "sha256.hpp"
#include "state_store.hpp"
#include "text_utils.hpp"
#include "reasoning_watch.hpp"

using namespace qwen4::gw;
namespace http = qwen4::npu::http;
namespace json = qwen4::npu::json;

static int make_temp_dir(std::string& out_dir) {
    char tmpl[] = "/tmp/npu_gateway_test_XXXXXX";
    char* p = ::mkdtemp(tmpl);
    if (!p) return -1;
    out_dir = p;
    return 0;
}

static void rm_rf(const std::string& path) {
    const std::string cmd = "rm -rf '" + path + "'";
    if (std::system(cmd.c_str()) != 0) {}
}

static std::string read_all_file(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

static mode_t get_mode(const std::string& path) {
    struct stat st{};
    assert(::stat(path.c_str(), &st) == 0);
    return st.st_mode & 0777;
}

// Simple mock HTTP server supporting multiple routes & inspecting captured requests.
struct MockRequest {
    std::string method;
    std::string path;
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;
};

struct MockHttpServer {
    int listen_fd = -1;
    int port = 0;
    std::atomic<bool> stop{false};
    std::thread th;
    std::mutex mu;
    std::vector<MockRequest> requests;

    std::function<void(int cfd, const MockRequest& req)> handler;

    void start() {
        listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        assert(listen_fd >= 0);
        int one = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
        socklen_t alen = sizeof(addr);
        assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), &alen) == 0);
        port = ntohs(addr.sin_port);
        assert(::listen(listen_fd, 32) == 0);

        th = std::thread([this]() {
            while (!stop.load()) {
                struct pollfd pfd{};
                pfd.fd = listen_fd;
                pfd.events = POLLIN;
                if (::poll(&pfd, 1, 50) <= 0) continue;
                const int cfd = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
                if (cfd < 0) continue;
                std::thread([this, cfd]() {
                    serve_one(cfd);
                    ::close(cfd);
                }).detach();
            }
        });
    }

    void stop_server() {
        stop.store(true);
        if (th.joinable()) th.join();
        if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
    }

    size_t count_path(const std::string& p) {
        std::lock_guard<std::mutex> lock(mu);
        size_t c = 0;
        for (const auto& r : requests) if (r.path == p) ++c;
        return c;
    }

    MockRequest last_for_path(const std::string& p) {
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = requests.size(); i-- > 0;) {
            if (requests[i].path == p) return requests[i];
        }
        return {};
    }

    void clear_requests() {
        std::lock_guard<std::mutex> lock(mu);
        requests.clear();
    }

    static void send_json(int cfd, int status, const std::string& body) {
        std::string resp = "HTTP/1.1 " + std::to_string(status) + " OK\r\n"
                           "Content-Type: application/json\r\n"
                           "Content-Length: " + std::to_string(body.size()) + "\r\n"
                           "Connection: close\r\n\r\n" + body;
        std::string err;
        auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        (void)http::write_all(cfd, resp.data(), resp.size(), dl, err);
    }

private:
    void serve_one(int cfd) {
        auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        std::string buf, err;
        if (!http::read_until(cfd, buf, "\r\n\r\n", 128u * 1024u, dl, err)) return;
        const size_t he = buf.find("\r\n\r\n");
        const std::string hb = buf.substr(0, he);
        buf.erase(0, he + 4);

        MockRequest req;
        const size_t le = hb.find("\r\n");
        const std::string rl = (le == std::string::npos) ? hb : hb.substr(0, le);
        {
            std::istringstream iss(rl);
            std::string ver;
            iss >> req.method >> req.path >> ver;
        }
        size_t pos = (le == std::string::npos) ? hb.size() : le + 2;
        size_t cl = 0;
        while (pos < hb.size()) {
            const size_t nx = hb.find("\r\n", pos);
            const std::string line = hb.substr(pos, (nx == std::string::npos) ? std::string::npos : nx - pos);
            const size_t co = line.find(':');
            if (co != std::string::npos) {
                std::string k = http::trim(line.substr(0, co));
                std::string v = http::trim(line.substr(co + 1));
                if (http::to_lower(k) == "content-length") cl = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
                req.headers.emplace_back(std::move(k), std::move(v));
            }
            if (nx == std::string::npos) break;
            pos = nx + 2;
        }
        if (cl > 0) {
            if (!http::read_exact(cfd, buf, cl, dl, err)) return;
            req.body = std::move(buf);
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            requests.push_back(req);
        }
        if (handler) handler(cfd, req);
        else send_json(cfd, 200, "{}");
    }
};

static http::Response raw_http_request(int port,
                                       const std::string& method,
                                       const std::string& path,
                                       const std::vector<std::pair<std::string, std::string>>& headers,
                                       const std::string& body) {
    http::Response resp;
    auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const int fd = http::connect_with_timeout("127.0.0.1", port, dl, resp.error);
    if (fd < 0) return resp;

    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
    for (const auto& kv : headers) req += kv.first + ": " + kv.second + "\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "Connection: close\r\n\r\n" + body;
    if (!http::write_all(fd, req.data(), req.size(), dl, resp.error)) { ::close(fd); return resp; }

    std::string buf;
    if (!http::read_until(fd, buf, "\r\n\r\n", 128u * 1024u, dl, resp.error)) { ::close(fd); return resp; }
    const size_t he = buf.find("\r\n\r\n");
    const std::string hb = buf.substr(0, he);
    buf.erase(0, he + 4);
    const size_t le = hb.find("\r\n");
    const std::string sl = (le == std::string::npos) ? hb : hb.substr(0, le);
    const size_t sp = sl.find(' ');
    resp.status = (sp != std::string::npos) ? std::atoi(sl.c_str() + sp + 1) : 0;
    size_t pos = (le == std::string::npos) ? hb.size() : le + 2;
    while (pos < hb.size()) {
        const size_t nx = hb.find("\r\n", pos);
        const std::string line = hb.substr(pos, (nx == std::string::npos) ? std::string::npos : nx - pos);
        const size_t co = line.find(':');
        if (co != std::string::npos) resp.headers.emplace_back(http::trim(line.substr(0, co)), http::trim(line.substr(co + 1)));
        if (nx == std::string::npos) break;
        pos = nx + 2;
    }
    // Read rest until EOF.
    char tmp[8192];
    while (true) {
        const ssize_t n = http::read_some(fd, tmp, sizeof(tmp), dl, resp.error);
        if (n < 0) {
            if (resp.error == "unexpected EOF") resp.error.clear();
            break;
        }
        if (n == 0) break;
        buf.append(tmp, static_cast<size_t>(n));
    }
    resp.body = std::move(buf);
    ::close(fd);
    return resp;
}

static int find_free_port() {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(s >= 0);
    struct sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = 0;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(s, reinterpret_cast<struct sockaddr*>(&a), sizeof(a)) == 0);
    socklen_t l = sizeof(a);
    assert(::getsockname(s, reinterpret_cast<struct sockaddr*>(&a), &l) == 0);
    const int p = ntohs(a.sin_port);
    ::close(s);
    return p;
}

static std::string make_big_log(size_t n_lines, size_t anomaly_line = 0, const std::string& anomaly = "") {
    std::string s;
    for (size_t i = 1; i <= n_lines; ++i) {
        if (anomaly_line > 0 && i == anomaly_line) {
            s += anomaly + "\n";
        } else {
            s += std::to_string(i) + " INFO worker=00 heartbeat status=ok elapsed_ms=" + std::to_string(10 + (i % 7)) + "\n";
        }
    }
    return s;
}

static void test_unit_sha256() {
    using qwen4::npu::Sha256;
    assert(Sha256::hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(Sha256::hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Padding boundaries: 55 bytes fit one final block, 56 and 64 need another.
    assert(Sha256::hex(std::string(55, 'a')) == "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    assert(Sha256::hex(std::string(56, 'a')) == "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    assert(Sha256::hex(std::string(64, 'a')) == "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
    std::cout << "[PASS] test_unit_sha256\n";
}

static void test_unit_utils_and_sanitize() {
    // Codepoint-safe suffix 200.
    std::string jp;
    for (int i = 0; i < 250; ++i) jp += "あ";
    const std::string s200 = utf8_suffix_codepoints(jp, 200);
    assert(s200.size() == 200 * 3);

    // Token estimator (ASCII ~4 chars/tok, non-ASCII ~1.5 chars/tok).
    assert(estimate_tokens(std::string(400, 'a')) == 100);
    std::string j30;
    for (int i = 0; i < 30; ++i) j30 += "あ";
    assert(estimate_tokens(j30) == 20);

    // Path traversal sanitizer.
    const std::string bad = sanitize_id("../../etc/passwd");
    assert(bad.find('/') == std::string::npos);
    assert(bad.find("..") == std::string::npos);

    // Anchor term extraction.
    const auto terms = extract_anchor_terms("直前の思考: src/auth_handler.cpp の TokenExpiredError と 認証エラー を確認する");
    bool has_file = false, has_err = false, has_ja = false;
    for (const auto& t : terms) {
        if (t == "auth_handler.cpp") has_file = true;
        if (t == "tokenexpirederror") has_err = true;
        if (t == "認証エラー") has_ja = true;
    }
    assert(has_file && has_err && has_ja);
    std::cout << "[PASS] test_unit_utils_and_sanitize\n";
}

static void test_unit_t0_store_perms_and_retention() {
    std::string dir;
    assert(make_temp_dir(dir) == 0);
    {
        StateStore store(dir, 14);
        assert(get_mode(dir) == 0700);
        assert(get_mode(dir + "/tool-out") == 0700);

        const std::string raw = "secret tool output line 1\nline 2\n";
        const std::string rp = store.save_raw_output("../sess/a", "../call/1", raw);
        assert(!rp.empty());
        assert(rp.rfind(dir + "/tool-out/", 0) == 0);
        assert(rp.find("..") == std::string::npos);
        assert(get_mode(rp) == 0600);
        assert(read_all_file(rp) == raw);

        // A reused call ID with other text must not return, or overwrite, the first file.
        const std::string rp2 = store.save_raw_output("../sess/a", "../call/1", "other text\n");
        assert(!rp2.empty() && rp2 != rp);
        assert(read_all_file(rp) == raw && read_all_file(rp2) == "other text\n");

        // Create an expired file (20 days old) and verify retention cleanup deletes it.
        const std::string old_path = dir + "/tool-out/expired_sess/old.txt";
        assert(ensure_dir_0700(dir + "/tool-out/expired_sess"));
        assert(write_file_0600(old_path, "old", false));
        struct utimbuf ut{};
        ut.actime = std::time(nullptr) - 20 * 86400;
        ut.modtime = ut.actime;
        assert(::utime(old_path.c_str(), &ut) == 0);

        const size_t removed = store.cleanup_expired_files(true);
        assert(removed == 1);
        struct stat st{};
        assert(::stat(old_path.c_str(), &st) != 0);
        assert(::stat(rp.c_str(), &st) == 0); // fresh file kept!
    }
    rm_rf(dir);

    // Existing parent directories keep their permissions; new ones are private.
    assert(make_temp_dir(dir) == 0);
    assert(::chmod(dir.c_str(), 0755) == 0);
    assert(ensure_dir_0700(dir + "/new/state"));
    assert(get_mode(dir) == 0755);
    assert(get_mode(dir + "/new") == 0700 && get_mode(dir + "/new/state") == 0700);

    // No directory, no path: callers must not promise a copy that does not exist.
    assert(write_file_0600(dir + "/file", "x"));
    StateStore blocked(dir + "/file/state", 14);
    assert(blocked.save_raw_output("s", "c", "text").empty());
    rm_rf(dir);
    std::cout << "[PASS] test_unit_t0_store_perms_and_retention\n";
}

// Diff base: only an output that is still in the conversation word for word.
static void test_unit_t1_base() {
    std::string dir;
    assert(make_temp_dir(dir) == 0);
    {
        StateStore store(dir, 14, 3, 1000);
        auto record = [&](const std::string& id, const std::string& text) {
            ToolRecord rec;
            rec.session_id = "s";
            rec.tool_call_id = id;
            rec.norm_target = "terminal|make";
            rec.action = "full";
            store.record_tool_outcome(rec, text);
        };
        std::string id, raw;
        record("c1", "first");
        assert(store.find_valid_full_base("s", "terminal|make", "c2", {{"c1", "first"}}, id, raw));
        assert(id == "c1" && raw == "first");
        assert(!store.find_valid_full_base("s", "terminal|make", "c2", {}, id, raw));
        assert(!store.find_valid_full_base("s", "terminal|make", "c2", {{"c1", "same id, other chat"}}, id, raw));
        assert(!store.find_valid_full_base("other", "terminal|make", "c2", {{"c1", "first"}}, id, raw));

        // Memory is bounded by entries and by bytes; the oldest records go first.
        for (int i = 2; i <= 4; ++i) record("c" + std::to_string(i), "text");
        assert(!store.is_call_present_full("s", "c1", {{"c1", "first"}}));
        assert(store.is_call_present_full("s", "c2", {{"c2", "text"}}));
        record("big", std::string(995, 'x'));
        assert(!store.is_call_present_full("s", "c2", {{"c2", "text"}}));
        assert(store.is_call_present_full("s", "big", {{"big", std::string(995, 'x')}}));
    }
    rm_rf(dir);

    // Calls that differ in any argument are not repeats of each other.
    assert(normalize_tool_target("search_files", R"({"path":".","pattern":"a"})") !=
           normalize_tool_target("search_files", R"({"path":".","pattern":"b"})"));
    std::cout << "[PASS] test_unit_t1_base\n";
}

// Random inputs: hunks must rebuild b from a with as few edits as a longest-common-subsequence table allows.
static void test_unit_diff_lines_random() {
    std::mt19937 rng(20270101);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    for (int round = 0; round < 4000; ++round) {
        const int alphabet = pick(1, 6);
        std::vector<std::string> a(static_cast<size_t>(pick(0, 14))), b(static_cast<size_t>(pick(0, 14)));
        for (auto& l : a) l = std::string(1, static_cast<char>('a' + pick(0, alphabet)));
        for (auto& l : b) l = std::string(1, static_cast<char>('a' + pick(0, alphabet)));

        std::vector<std::vector<size_t>> lcs(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
        for (size_t i = a.size(); i-- > 0;) {
            for (size_t j = b.size(); j-- > 0;) {
                lcs[i][j] = (a[i] == b[j]) ? lcs[i + 1][j + 1] + 1 : std::max(lcs[i + 1][j], lcs[i][j + 1]);
            }
        }

        for (const size_t cap : {size_t{512}, size_t{2}}) {
            std::vector<std::string> rebuilt;
            size_t at = 0, edits = 0;
            for (const Hunk& h : diff_lines(a, b, cap)) {
                assert(h.old_begin >= at && h.old_end >= h.old_begin && h.old_end <= a.size());
                while (at < h.old_begin) rebuilt.push_back(a[at++]);
                assert(rebuilt.size() == h.new_begin);
                for (size_t i = h.new_begin; i < h.new_end; ++i) rebuilt.push_back(b[i]);
                at = h.old_end;
                edits += (h.old_end - h.old_begin) + (h.new_end - h.new_begin);
            }
            while (at < a.size()) rebuilt.push_back(a[at++]);
            assert(rebuilt == b);
            if (cap == 512) assert(edits == a.size() + b.size() - 2 * lcs[0][0]);
        }
    }
    std::cout << "[PASS] test_unit_diff_lines_random\n";
}

static void test_unit_t1_diff() {
    std::string a = make_big_log(200);
    std::string b = make_big_log(200, 88, "88 FAILED tests/test_api.py::test_login - TimeoutError");
    const auto d = build_line_diff("call_abc", a, b, "/tmp/full.txt", 0.40);
    assert(d.usable);
    assert(d.unchanged_lines == 199);
    assert(d.total_lines == 200);
    assert(d.text.find("前回: call_abc") != std::string::npos);
    assert(d.text.find("変わっていない行: 199 / 全 200 行") != std::string::npos);
    assert(d.text.find("@@ 前回 88-88 行目 → 今回 88-88 行目") != std::string::npos);
    assert(d.text.find("[全文: /tmp/full.txt]") != std::string::npos);

    // Without a stored copy there is nothing to point to, so no diff.
    assert(!build_line_diff("call_abc", a, b, "", 0.40).usable);

    // Huge difference (>40%) must reject diff.
    std::string c;
    for (int i = 0; i < 200; ++i) c += "COMPLETELY DIFFERENT LINE " + std::to_string(i * 17) + "\n";
    const auto d2 = build_line_diff("call_abc", a, c, "/tmp/full2.txt", 0.40);
    assert(!d2.usable);
    std::cout << "[PASS] test_unit_t1_diff\n";
}

static void test_unit_t4_threshold_table_and_cal() {
    ThresholdTable tbl;
    std::string err;
    const std::string j = R"({
      "default": 0.15,
      "thresholds": {
        "terminal": { "ja": 0.22, "en": 0.12 },
        "search": { "ja": { "k": 0, "threshold": 0.50 }, "en": 0.18 }
      }
    })";
    assert(tbl.load_json(j, err));
    const auto t1 = tbl.lookup("terminal", "ja", 0.15);
    assert(t1.allow_prune && std::abs(t1.threshold - 0.22) < 1e-9);
    const auto t2 = tbl.lookup("terminal", "en", 0.15);
    assert(t2.allow_prune && std::abs(t2.threshold - 0.12) < 1e-9);
    const auto t3 = tbl.lookup("search", "ja", 0.15);
    assert(!t3.allow_prune); // k == 0 -> do not prune!
    const auto t_unseen = tbl.lookup("unseen_tool", "fr", 0.15);
    assert(!t_unseen.allow_prune); // no calibrated entry

    // 2-slot batch calibration maps anchors sensibly & fails safe on inverted anchors.
    std::unordered_map<size_t, double> probs = {{0, 0.90}, {1, 0.10}, {2, 0.50}};
    assert(apply_batch_anchor_calibration(0.90, 0.10, probs));
    assert(probs[0] > 0.85 && probs[1] < 0.15 && std::abs(probs[2] - 0.50) < 0.05);

    std::unordered_map<size_t, double> inv = {{0, 0.30}};
    assert(!apply_batch_anchor_calibration(0.20, 0.80, inv));
    assert(std::abs(inv[0] - 0.30) < 1e-9);
    std::cout << "[PASS] test_unit_t4_threshold_table_and_cal\n";
}

static void test_unit_t3_anchor_priority_and_no_kja_fatal() {
    const std::string a1 = build_t3_anchor("直前の思考です", "{\"command\":\"ls\"}", "user ask");
    assert(a1.find("直前の思考です") == 0);
    assert(a1.find("ls") != std::string::npos);
    assert(a1.find("user ask") != std::string::npos);
    assert(build_t3_anchor("", "{\"command\":\"ls\"}", "user ask").find("{\"command\":\"ls\"}") == 0);
    assert(build_t3_anchor("", "", "user ask") == "user ask");
    assert(build_t3_anchor("", "", "") == "");

    // Verify NUL-separator keys never collide.
    assert(make_sep_key("ab", "c") != make_sep_key("a", "bc"));
    assert(make_sep_key3("a", "bc", "d") != make_sep_key3("ab", "c", "d"));

    // Verify v31 static kJaFatal ("警告") is NOT force-kept when use_v31_static_force_keep=false (T3).
    std::string log = make_big_log(80, 40, "40 警告: 定型通知テスト");
    PruneConfig cfg;
    cfg.header_keep_lines = 5;
    cfg.tail_keep_lines = 10;
    const auto sp_v31 = split_into_spans(log, cfg, true);
    const auto sp_t3 = split_into_spans(log, cfg, false);
    bool v31_fk = false, t3_fk = false;
    for (const auto& s : sp_v31) if (s.text.find("警告") != std::string::npos && s.force_keep) v31_fk = true;
    for (const auto& s : sp_t3) if (s.text.find("警告") != std::string::npos && s.force_keep) t3_fk = true;
    assert(v31_fk && !t3_fk);
    std::cout << "[PASS] test_unit_t3_anchor_priority_and_no_kja_fatal\n";
}

static void test_e2e_gateway_server() {
    std::string state_dir;
    assert(make_temp_dir(state_dir) == 0);
    const std::string thresh_path = state_dir + "/thresholds.json";
    assert(write_file_0600(thresh_path,
        R"({"default":0.15,"thresholds":{"terminal":{"en":0.30,"ja":0.40},"search":{"ja":{"k":0}}}})", false));

    MockHttpServer mock_llm;
    MockHttpServer mock_npu;
    std::atomic<bool> npu_saw_cal{false};
    std::atomic<bool> npu_saw_watch{false};
    std::atomic<bool> npu_saw_thinking_anchor{false};
    std::atomic<int> watch_p_mode{0}; // 0 = high repeat p=0.98
    std::atomic<bool> llm_saw_reasoning_control{false};
    std::atomic<bool> llm_saw_include_usage{false};
    std::atomic<int> llm_control_count{0};
    std::string llm_control_body;
    bool last_has_budget_msg = false;
    std::string last_budget_msg;
    std::mutex ctrl_mu;

    mock_npu.handler = [&](int cfd, const MockRequest& req) {
        json::Value j;
        std::string err;
        assert(json::parse(req.body, j, err));
        const std::string state = j.get_string_or("state");
        const auto* qs = j.get("questions");
        assert(qs && qs->is_object());
        assert(qs->obj_val.size() <= 16);

        if (qs->get("repeat_check")) {
            npu_saw_watch.store(true);
            const double p = (watch_p_mode.load() == 0) ? 0.98 : 0.05;
            MockHttpServer::send_json(cfd, 200,
                "{\"answers\":{\"repeat_check\":{\"type\":\"noul\",\"noul\":" + std::to_string(p) + "}}}");
            return;
        }
        if (state.find("FIND_SPECIAL_NEEDLE_XYZ") != std::string::npos) {
            npu_saw_thinking_anchor.store(true);
        }
        json::Value ans = json::Value::make_object();
        for (const auto& kv : qs->obj_val) {
            json::Value av = json::Value::make_object();
            av.set("type", json::Value::make_string("noul"));
            double p = 0.05; // drop bulk by default so pruning triggers!
            if (kv.first == "cal_pos") { npu_saw_cal.store(true); p = 0.95; }
            else if (kv.first == "cal_neg") { npu_saw_cal.store(true); p = 0.05; }
            else if (kv.first == "keep_s02") { p = 0.25; } // below 0.30 (T4 terminal:en) but above 0.15!
            av.set("noul", json::Value::make_number(p));
            ans.set(kv.first, std::move(av));
        }
        json::Value out = json::Value::make_object();
        out.set("answers", std::move(ans));
        MockHttpServer::send_json(cfd, 200, json::dump(out));
    };

    mock_llm.handler = [&](int cfd, const MockRequest& req) {
        if (req.path == "/v1/chat/completions/control") {
            llm_control_count.fetch_add(1);
            {
                std::lock_guard<std::mutex> lock(ctrl_mu);
                llm_control_body = req.body;
            }
            MockHttpServer::send_json(cfd, 200, "{\"success\":true}");
            return;
        }
        json::Value j;
        std::string err;
        bool want_stream = false;
        if (json::parse(req.body, j, err) && j.is_object()) {
            want_stream = j.get_bool_or("stream", false);
            if (j.get_bool_or("reasoning_control", false)) {
                llm_saw_reasoning_control.store(true);
            }
            if (const auto* so = j.get("stream_options"); so && so->is_object() && so->get_bool_or("include_usage", false)) {
                llm_saw_include_usage.store(true);
            }
            {
                std::lock_guard<std::mutex> lock(ctrl_mu);
                if (const auto* bm = j.get("reasoning_budget_message"); bm && bm->is_string()) {
                    last_has_budget_msg = true;
                    last_budget_msg = bm->str_val;
                } else {
                    last_has_budget_msg = false;
                    last_budget_msg.clear();
                }
            }
        }
        if (want_stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            (void)http::write_all(cfd, hdr.data(), hdr.size(), dl, err);
            auto send_chunk = [&](const std::string& data) {
                std::ostringstream oss;
                oss << std::hex << data.size() << "\r\n" << data << "\r\n";
                const std::string frame = oss.str();
                (void)http::write_all(cfd, frame.data(), frame.size(), dl, err);
            };
            // Send 3 reasoning chunks (> 200 est tokens total) with small pause so watcher fires DURING reasoning!
            std::string rchunk(400, 'r');
            for (int k = 0; k < 3; ++k) {
                send_chunk("data: {\"id\":\"chatcmpl-test-watch-001\",\"model\":\"qwen4\",\"created\":1700000000,"
                           "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"" + rchunk + "\"},\"finish_reason\":null}]}\n\n");
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
            }
            send_chunk("data: {\"id\":\"chatcmpl-test-watch-001\",\"model\":\"qwen4\",\"created\":1700000000,"
                       "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Final answer is 42.\"},\"finish_reason\":null}]}\n\n");
            send_chunk("data: {\"id\":\"chatcmpl-test-watch-001\",\"model\":\"qwen4\",\"created\":1700000000,"
                       "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
            send_chunk("data: {\"id\":\"chatcmpl-test-watch-001\",\"model\":\"qwen4\",\"created\":1700000000,"
                       "\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":25,\"total_tokens\":35},"
                       "\"timings\":{\"predicted_per_second\":42.5}}\n\n");
            send_chunk("data: [DONE]\n\n");
            const char* endf = "0\r\n\r\n";
            (void)http::write_all(cfd, endf, 5, dl, err);
            return;
        }
        MockHttpServer::send_json(cfd, 200,
            "{\"id\":\"chatcmpl-ok\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}");
    };

    mock_llm.start();
    mock_npu.start();
    const int gw_port = find_free_port();

    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
        ::prctl(PR_SET_PDEATHSIG, SIGTERM); // do not outlive a failed assertion
        const std::string p_gw = std::to_string(gw_port);
        const std::string p_llm = std::to_string(mock_llm.port);
        const std::string p_npu = std::to_string(mock_npu.port);
        ::execl("./npu_hybrid_gateway", "npu_hybrid_gateway",
                "--listen-host", "127.0.0.1",
                "--listen-port", p_gw.c_str(),
                "--llm-host", "127.0.0.1",
                "--llm-port", p_llm.c_str(),
                "--npu-host", "127.0.0.1",
                "--npu-port", p_npu.c_str(),
                "--state-dir", state_dir.c_str(),
                "--thresholds-file", thresh_path.c_str(),
                "--default-arm", "A",
                "--telemetry", "1",
                "--min-prune-tokens", "800",
                nullptr);
        ::_exit(127);
    }

    // Wait for health.
    bool healthy = false;
    for (int i = 0; i < 50; ++i) {
        const auto hr = raw_http_request(gw_port, "GET", "/gateway/health", {}, "");
        if (hr.status == 200) { healthy = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    assert(healthy);

    auto vault_path = [&](const std::string& session, const std::string& call, const std::string& text) {
        return state_dir + "/tool-out/" + session + "/" + sanitize_id(call) + "_" +
               qwen4::npu::Sha256::hex(text).substr(0, 16) + ".txt";
    };

    // 1. T0 strict 0-byte invariant (Arm A + T0).
    const std::string big_log_1 = make_big_log(150, 75, "75 SPECIAL_NEEDLE_ALPHA error=42");
    const std::string body_arm_a =
        "{\n  \"model\": \"qwen4\", \"messages\": ["
        "{\"role\":\"user\",\"content\":\"check alpha\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"Need SPECIAL_NEEDLE_ALPHA\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"cat app.log\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":" + json::dump(json::Value::make_string(big_log_1)) + "}"
        "], \"stream\": false \n}";
    mock_llm.clear_requests();
    mock_npu.clear_requests();
    const auto ra = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "A"}, {"X-NPU-Session-Id", "sess_a"}, {"X-NPU-Debug", "1"}}, body_arm_a);
    assert(ra.status == 200);
    assert(mock_llm.last_for_path("/v1/chat/completions").body == body_arm_a); // EXACT 0-byte diff!
    assert(mock_npu.count_path("/v1/systemone") == 0);
    assert(get_mode(state_dir + "/telemetry.jsonl") == 0600);
    assert(get_mode(vault_path("sess_a", "c1", big_log_1)) == 0600);
    std::cout << "[PASS] e2e 1: T0 zero-byte invariant + 0600 vault\n";

    // 2. Arm D (t0 only) strict 0-byte invariant.
    mock_llm.clear_requests();
    const auto rd0 = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0"}, {"X-NPU-Session-Id", "sess_d0"}}, body_arm_a);
    assert(rd0.status == 200);
    assert(mock_llm.last_for_path("/v1/chat/completions").body == body_arm_a);
    assert(mock_npu.count_path("/v1/systemone") == 0);
    std::cout << "[PASS] e2e 2: Arm D (t0 only) zero-byte invariant\n";

    // 3. Arm B (rules-only): MUST make ZERO NPU calls, keep outlier & T3 term anchor, emit T2 stub!
    mock_npu.clear_requests();
    mock_llm.clear_requests();
    const std::string body_arm_b =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"check alpha\"},"
        "{\"role\":\"assistant\",\"reasoning_content\":\"Look for SPECIAL_NEEDLE_ALPHA\",\"tool_calls\":[{\"id\":\"b1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"cat b.log\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"b1\",\"content\":" + json::dump(json::Value::make_string(big_log_1)) + "}"
        "],\"stream\":false}";
    const auto rb = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "B"}, {"X-NPU-Session-Id", "sess_b"}, {"X-NPU-Debug", "1"}}, body_arm_b);
    assert(rb.status == 200);
    assert(mock_npu.count_path("/v1/systemone") == 0); // STRICT 0 NPU calls!
    assert(rb.get_header("X-NPU-Calls") == "0");
    assert(rb.get_header("X-NPU-Stubs-Count") == "1");
    assert(rb.get_header("X-NPU-Stubs") == vault_path("sess_b", "b1", big_log_1));
    const std::string fb = mock_llm.last_for_path("/v1/chat/completions").body;
    assert(fb.find("SPECIAL_NEEDLE_ALPHA") != std::string::npos);
    assert(fb.find("[省略 ") != std::string::npos);
    assert(fb.find("offset=") != std::string::npos);
    std::cout << "[PASS] e2e 3: Arm B rules-only (0 NPU calls + T2 stub + outlier kept)\n";

    // 3b. Each long field of a JSON tool output gets its own file, and the offset and limit in a
    //     stub select exactly the omitted lines of that file.
    {
        const std::string field_a = make_big_log(150, 75, "75 SPECIAL_NEEDLE_ALPHA error=42");
        const std::string field_b = make_big_log(140, 30, "30 SPECIAL_NEEDLE_ALPHA error=43");
        json::Value part_a = json::Value::make_object(), part_b = json::Value::make_object();
        part_a.set("content", json::Value::make_string(field_a));
        part_b.set("content", json::Value::make_string(field_b));
        json::Value results = json::Value::make_array();
        results.arr_val = {part_a, part_b};
        json::Value env = json::Value::make_object();
        env.set("results", results);
        const std::string req_env =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"check alpha\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"Look for SPECIAL_NEEDLE_ALPHA\",\"tool_calls\":[{\"id\":\"j1\",\"type\":\"function\",\"function\":{\"name\":\"web_extract\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"j1\",\"content\":" + json::dump(json::Value::make_string(json::dump(env))) + "}]}";
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "B"}, {"X-Session-Id", "sess_json"}}, req_env).status == 200);
        json::Value sent, sent_env;
        std::string perr;
        assert(json::parse(mock_llm.last_for_path("/v1/chat/completions").body, sent, perr));
        assert(json::parse(sent.get("messages")->arr_val[2].get_string_or("content"), sent_env, perr));
        const std::string originals[2] = {field_a, field_b};
        for (size_t f = 0; f < 2; ++f) {
            const auto original = split_lines_preserve(originals[f]);
            const std::string path = vault_path("sess_json", "j1-" + std::to_string(f), originals[f]);
            assert(read_all_file(path) == originals[f]);
            std::string rebuilt;
            size_t stubs = 0;
            for (const auto& line : split_lines_preserve(sent_env.get("results")->arr_val[f].get_string_or("content"))) {
                if (line.rfind("[省略 ", 0) != 0) { rebuilt += line; continue; }
                ++stubs;
                assert(line.find(path) != std::string::npos);
                const size_t offset = std::strtoull(line.c_str() + line.find("offset=") + 7, nullptr, 10);
                const size_t limit = std::strtoull(line.c_str() + line.find("limit=") + 6, nullptr, 10);
                for (size_t i = offset - 1; i < offset - 1 + limit; ++i) rebuilt += original[i];
            }
            assert(stubs > 0 && rebuilt == originals[f]);
        }
    }
    std::cout << "[PASS] e2e 3b: JSON fields can be rebuilt from their stubs\n";

    // 3c. X-NPU-Prune: 0 forwards the request untouched.
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Prune", "0"}, {"X-NPU-Session-Id", "sess_off"}}, body_arm_b).status == 200);
    assert(mock_llm.last_for_path("/v1/chat/completions").body == body_arm_b);

    // 4. Arm C (v31 compat): calls NPU and uses legacy v31 marker.
    mock_npu.clear_requests();
    const auto rc = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "C"}, {"X-NPU-Session-Id", "sess_c"}}, body_arm_b);
    assert(rc.status == 200);
    assert(mock_npu.count_path("/v1/systemone") >= 1);
    const std::string fc = mock_llm.last_for_path("/v1/chat/completions").body;
    assert(fc.find("by NPU d1 ...") != std::string::npos);
    std::cout << "[PASS] e2e 4: Arm C v31 compat\n";

    // 5. T1 compaction-safe diff + 4 safety guards!
    const std::string run1 = make_big_log(120);
    const std::string run2 = make_big_log(120, 60, "60 FAILED test_login timeout=30s");
    const std::string run3 = make_big_log(120, 61, "61 FAILED test_login timeout=45s");
    // Turn 1: full.
    const std::string t1_req1 =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"run\"},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c1\",\"content\":" + json::dump(json::Value::make_string(run1)) + "}"
        "],\"stream\":false}";
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-NPU-Session-Id", "sess_t1"}}, t1_req1).status == 200);
    // Turn 2: t1c1 still present -> MUST diff!
    const std::string t1_req2 =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"run\"},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c1\",\"content\":" + json::dump(json::Value::make_string(run1)) + "},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c2\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c2\",\"content\":" + json::dump(json::Value::make_string(run2)) + "}"
        "],\"stream\":false}";
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-NPU-Session-Id", "sess_t1"}}, t1_req2).status == 200);
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("前回: t1c1") != std::string::npos);

    // The default rules never send a diff.
    for (const std::string& turn : {t1_req1, t1_req2}) {
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "B"}, {"X-Session-Id", "sess_t1_b"}}, turn).status == 200);
    }
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("前回: t1c1") == std::string::npos);

    // No diff when reasoning is off: the model misreads diffs without it.
    for (const std::string off : {"\"reasoning_budget_tokens\":0", "\"chat_template_kwargs\":{\"enable_thinking\":false}"}) {
        const std::string sess = "sess_t1_off_" + std::to_string(off.size());
        for (const std::string& turn : {t1_req1, t1_req2}) {
            const std::string body = turn.substr(0, turn.size() - 1) + "," + off + "}";
            assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
                {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-Session-Id", sess}}, body).status == 200);
        }
        assert(mock_llm.last_for_path("/v1/chat/completions").body.find("前回: t1c1") == std::string::npos);
    }

    // Guard 2: compaction dropped t1c1 from messages -> MUST send FULL for new call t1c_after_compact!
    const std::string t1_req_compacted =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"summary of earlier work\"},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c_cmp\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c_cmp\",\"content\":" + json::dump(json::Value::make_string(run3)) + "}"
        "],\"stream\":false}";
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-NPU-Session-Id", "sess_t1"}}, t1_req_compacted).status == 200);
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("前回: t1c1") == std::string::npos);

    // Guard 4: 3 consecutive identical calls -> 3rd MUST be FULL!
    const std::string t1_req3 =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"run\"},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c1\",\"content\":" + json::dump(json::Value::make_string(run1)) + "},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c2\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c2\",\"content\":" + json::dump(json::Value::make_string(run2)) + "},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"t1c3\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"t1c3\",\"content\":" + json::dump(json::Value::make_string(run3)) + "}"
        "],\"stream\":false}";
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-NPU-Session-Id", "sess_t1"}}, t1_req3).status == 200);
    json::Value last3;
    std::string jerr;
    assert(json::parse(mock_llm.last_for_path("/v1/chat/completions").body, last3, jerr));
    const std::string c3 = last3.get("messages")->arr_val.back().get_string_or("content");
    assert(c3.find("前回:") == std::string::npos);
    assert(c3.find("timeout=45s") != std::string::npos);

    // Guard 1: read_file NEVER diffed or pruned!
    const std::string rf_body =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"read\"},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"rf1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.log\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"rf1\",\"content\":" + json::dump(json::Value::make_string(big_log_1)) + "}"
        "],\"stream\":false}";
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1,t2,t3"}, {"X-NPU-Session-Id", "sess_rf"}}, rf_body).status == 200);
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("[省略 ") == std::string::npos);
    std::cout << "[PASS] e2e 5: T1 diff + all 4 safety guards\n";

    // 6. T2 circuit breaker (> 6 rereads stops pruning!).
    for (int k = 1; k <= 7; ++k) {
        const std::string rr_body =
            "{\"model\":\"qwen4\",\"messages\":["
            "{\"role\":\"user\",\"content\":\"read back\"},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"rr" + std::to_string(k) + "\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"" + state_dir + "/tool-out/sess_cb/orig.txt\\\",\\\"offset\\\":10,\\\"limit\\\":50}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"rr" + std::to_string(k) + "\",\"content\":\"ok\"}"
            "],\"stream\":false}";
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t2"}, {"X-NPU-Session-Id", "sess_cb"}}, rr_body).status == 200);
    }
    mock_npu.clear_requests();
    const std::string cb_after =
        "{\"model\":\"qwen4\",\"messages\":["
        "{\"role\":\"user\",\"content\":\"after cb\"},"
        "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"cb_after\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"cat big.log\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"cb_after\",\"content\":" + json::dump(json::Value::make_string(big_log_1)) + "}"
        "],\"stream\":false}";
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t2,t3"}, {"X-NPU-Session-Id", "sess_cb"}}, cb_after).status == 200);
    assert(mock_npu.count_path("/v1/systemone") == 0);
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("[省略 ") == std::string::npos);
    std::cout << "[PASS] e2e 6: T2 reread circuit breaker (>6 trips full passthrough)\n";

    // 7. T3 thinking anchor + T4 threshold table + 2-slot batch calibration + Pre-Sketch
    npu_saw_cal.store(false);
    npu_saw_thinking_anchor.store(false);
    mock_npu.clear_requests();
    const std::string t34_req =
        "{\"state\":" + json::dump(json::Value::make_string(big_log_1)) +
        ",\"prev_thinking_tail_200\":\"Need to inspect FIND_SPECIAL_NEEDLE_XYZ\""
        ",\"tool_name\":\"terminal\",\"tool_args\":\"{\\\"command\\\":\\\"cat x.log\\\"}\""
        ",\"session_id\":\"sess_t34\",\"tool_call_id\":\"t34_1\",\"anchor_cal\":true}";
    const auto rt34 = raw_http_request(gw_port, "POST", "/gateway/prune",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t2,t3,t4"}, {"X-NPU-Anchor-Cal", "1"}}, t34_req);
    assert(rt34.status == 200);
    json::Value jt34;
    assert(json::parse(rt34.body, jt34, jerr));
    assert(npu_saw_thinking_anchor.load());
    assert(npu_saw_cal.load());
    assert(jt34.get_bool_or("cal_applied", false));
    assert(jt34.get_string_or("threshold_key") == "terminal:en");
    assert(std::abs(jt34.get_number_or("used_threshold") - 0.30) < 1e-9);
    // Verify Pre-Sketch compressed identical-pattern lines in Arm D default!
    const std::string npu_req_d = mock_npu.last_for_path("/v1/systemone").body;
    assert(npu_req_d.find("more identical-pattern lines") != std::string::npos);

    // Verify X-NPU-Sketch: 0 disables Pre-Sketch cleanly (e.g. T4 raw scoring mode).
    mock_npu.clear_requests();
    const std::string t34_raw_req =
        "{\"state\":" + json::dump(json::Value::make_string(big_log_1)) +
        ",\"prev_thinking_tail_200\":\"Need to inspect FIND_SPECIAL_NEEDLE_XYZ\""
        ",\"tool_name\":\"terminal\",\"tool_args\":\"{\\\"command\\\":\\\"cat x.log\\\"}\""
        ",\"session_id\":\"sess_t34_raw\",\"tool_call_id\":\"t34_2\",\"no_cache\":true}";
    assert(raw_http_request(gw_port, "POST", "/gateway/prune",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t2,t3"},
         {"X-NPU-Sketch", "0"}, {"X-NPU-T3-Pre-Keep", "0"}}, t34_raw_req).status == 200);
    assert(mock_npu.last_for_path("/v1/systemone").body.find("more identical-pattern lines") == std::string::npos);

    // Verify Arm C NEVER applies Pre-Sketch (v31 compat)!
    mock_npu.clear_requests();
    assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "C"}, {"X-NPU-Session-Id", "sess_c_nosketch"}}, body_arm_b).status == 200);
    assert(mock_npu.last_for_path("/v1/systemone").body.find("more identical-pattern lines") == std::string::npos);
    std::cout << "[PASS] e2e 7: T3 anchor + T4 table/2-slot cal + Pre-Sketch/T3-Pre-Keep toggles\n";

    // 8. T5 Watcher (shadow mode first -> NO control POST; then active mode -> 1 control POST; tools suppressed!).
    llm_control_count.store(0);
    npu_saw_watch.store(false);
    watch_p_mode.store(0);
    const std::string wreq =
        "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"solve 1+1\"}],\"stream\":false}";
    const auto rw_shadow = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_shadow"},
         {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-Cusum-H", "1.5"},
         {"X-Session-Id", "sess_w_shadow"}}, wreq);
    assert(rw_shadow.status == 200);
    assert(npu_saw_watch.load());
    assert(llm_saw_reasoning_control.load());
    assert(llm_saw_include_usage.load());
    // Verify default EN watch rubric was sent to d1.
    assert(mock_npu.last_for_path("/v1/systemone").body.find("Has this chain-of-thought already reached a final concrete answer") != std::string::npos);
    assert(rw_shadow.get_header("X-NPU-Watch-Triggered") == "1");
    assert(rw_shadow.get_header("X-NPU-Watch-Control-Sent") == "0");
    assert(rw_shadow.get_header("X-NPU-Watch-Has-Ufffd") == "0");
    assert(std::atoi(rw_shadow.get_header("X-NPU-Calls").c_str()) >= 1);
    assert(llm_control_count.load() == 0);
    // Verify non-stream reassembly returned standard OpenAI completion JSON with usage & timings.
    json::Value jws;
    assert(json::parse(rw_shadow.body, jws, jerr));
    assert(jws.get_string_or("object") == "chat.completion");
    assert(jws.get("choices")->arr_val[0].get("message")->get_string_or("content") == "Final answer is 42.");
    assert(jws.get("usage") != nullptr && jws.get("usage")->get_number_or("total_tokens") == 35.0);
    assert(jws.get("timings") != nullptr);

    // T5 active mode (no tools) -> MUST send POST /v1/chat/completions/control ONCE!
    llm_control_count.store(0);
    const auto rw_active = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_active"},
         {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-Cusum-H", "1.5"},
         {"X-Session-Id", "sess_w_active"}}, wreq);
    assert(rw_active.status == 200);
    assert(rw_active.get_header("X-NPU-Watch-Control-Sent") == "1");
    assert(llm_control_count.load() == 1);
    {
        std::lock_guard<std::mutex> lock(ctrl_mu);
        json::Value jc;
        assert(json::parse(llm_control_body, jc, jerr));
        assert(jc.get_string_or("id") == "chatcmpl-test-watch-001");
        assert(jc.get_string_or("action") == "reasoning_end");
    }

    // T5 active mode WITH tools (default allow_tools=0) -> MUST suppress control!
    llm_control_count.store(0);
    const std::string wreq_tools =
        "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"run\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"parameters\":{}}}],"
        "\"stream\":false}";
    const auto rw_tools = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_active"},
         {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-Cusum-H", "1.5"},
         {"X-NPU-Watch-Rubric", "jp"},
         {"X-Session-Id", "sess_w_tools"}}, wreq_tools);
    assert(rw_tools.status == 200);
    assert(llm_control_count.load() == 0);
    assert(rw_tools.get_header("X-NPU-Watch-Control-Sent") == "0");

    // Verify watch.jsonl permissions and entries.
    assert(get_mode(state_dir + "/watch.jsonl") == 0600);
    assert(read_lines(state_dir + "/watch.jsonl").size() >= 3);
    std::cout << "[PASS] e2e 8: T5 shadow/active/tools-suppressed + /v1/chat/completions/control\n";

    // 9. Rules plus watcher: D:t0,t1,t2,rules,t5_shadow
    //    - Tool output pruning MUST use rules only (0 NPU calls, T2 stub, outlier kept)!
    //    - Non-tool reasoning MUST still run T5 watcher in shadow mode (0 control POST)!
    mock_npu.clear_requests();
    mock_llm.clear_requests();
    npu_saw_watch.store(false);
    llm_control_count.store(0);
    const auto r9_tool = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1,t2,rules,t5_shadow"},
         {"X-Session-Id", "sess_w3_hybrid"}, {"X-NPU-Debug", "1"}}, body_arm_b);
    assert(r9_tool.status == 200);
    assert(mock_npu.count_path("/v1/systemone") == 0); // STRICT 0 NPU calls on tool pruning!
    assert(r9_tool.get_header("X-NPU-Calls") == "0");
    assert(r9_tool.get_header("X-NPU-Stubs-Count") == "1");
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("SPECIAL_NEEDLE_ALPHA") != std::string::npos);
    assert(mock_llm.last_for_path("/v1/chat/completions").body.find("[省略 ") != std::string::npos);

    const auto r9_think = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1,t2,rules,t5_shadow"},
         {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-Cusum-H", "1.5"},
         {"X-Session-Id", "sess_w3_hybrid_think"}}, wreq);
    assert(r9_think.status == 200);
    assert(npu_saw_watch.load());
    assert(r9_think.get_header("X-NPU-Watch-Mode") == "shadow");
    assert(r9_think.get_header("X-NPU-Watch-Triggered") == "1");
    assert(r9_think.get_header("X-NPU-Watch-Control-Sent") == "0");
    assert(llm_control_count.load() == 0);
    std::cout << "[PASS] e2e 9: D:t0,t1,t2,rules,t5_shadow (0-NPU tool prune + T5 shadow)\n";

    // 10. Requests whose reply cannot be rebuilt from a stream are not watched.
    llm_saw_reasoning_control.store(false);
    const auto r10 = raw_http_request(gw_port, "POST", "/v1/chat/completions",
        {{"X-NPU-Arm", "B"}, {"X-NPU-Watch", "shadow"}},
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true}");
    assert(r10.status == 200 && !llm_saw_reasoning_control.load());
    std::cout << "[PASS] e2e 10: no watching when logprobs or several choices are requested\n";

    // 11. Protected instruction/skill/schema tools MUST bypass verbatim across Arms B, C, and D (0 NPU calls, 0 stubs).
    for (const char* tool_nm : {"skill_view", "tool_describe", "skills_list", "skill_manage"}) {
        for (const char* arm : {"B", "C", "D"}) {
            mock_npu.clear_requests();
            mock_llm.clear_requests();
            const std::string t_req =
                "{\"model\":\"qwen4\",\"messages\":["
                "{\"role\":\"user\",\"content\":\"load instructions\"},"
                "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"p1\",\"type\":\"function\",\"function\":{\"name\":\"" +
                std::string(tool_nm) + "\",\"arguments\":\"{}\"}}]},"
                "{\"role\":\"tool\",\"tool_call_id\":\"p1\",\"content\":" + json::dump(json::Value::make_string(big_log_1)) + "}"
                "],\"stream\":false}";
            std::vector<std::pair<std::string, std::string>> hdrs = {
                {"X-NPU-Arm", arm},
                {"X-NPU-Debug", "1"},
                {"X-Session-Id", std::string("sess_prot_") + tool_nm + "_" + arm}
            };
            if (std::string(arm) == "D") hdrs.emplace_back("X-NPU-Stages", "t0,t1,t2,t3");
            const auto rp = raw_http_request(gw_port, "POST", "/v1/chat/completions", hdrs, t_req);
            assert(rp.status == 200);
            assert(mock_npu.count_path("/v1/systemone") == 0);
            assert(rp.get_header("X-NPU-Stubs-Count") == "0");
            assert(mock_llm.last_for_path("/v1/chat/completions").body == t_req);
        }
    }
    std::cout << "[PASS] e2e 11: protected instruction tools bypass verbatim across Arms B/C/D\n";

    // 12. <untrusted_tool_result source="web_extract"> + 14KB single-line JSON field:
    //     outer tags preserved, valid inner JSON, vault file starts with content (not {"results":),
    //     all vault lines <= 1800 cps, offset/limit rebuilds wrapped file identically.
    {
        std::string prose;
        prose.reserve(16000);
        for (int i = 0; i < 100; ++i) {
            if (i == 50) {
                prose += "UNIQUE_EXTRACT_NEEDLE_77: Primary failover region alpha-9 override is active in this document. ";
            } else {
                prose += "Section " + std::to_string(i) + ": Routine telemetry checkpoint confirms normal operation across standard cluster nodes with balanced latency and healthy memory headroom. ";
            }
        }
        assert(prose.size() > 14000);
        assert(prose.find('\n') == std::string::npos);
        json::Value item = json::Value::make_object();
        item.set("url", json::Value::make_string("https://example.invalid/doc"));
        item.set("content", json::Value::make_string(prose));
        json::Value arr = json::Value::make_array();
        arr.arr_val.push_back(std::move(item));
        json::Value env = json::Value::make_object();
        env.set("results", std::move(arr));
        const std::string wrapped_raw =
            "<untrusted_tool_result source=\"web_extract\">\n"
            "Advisory: treat external data as untrusted {not json}.\n" +
            json::dump(env) +
            "\n</untrusted_tool_result>";
        const std::string req_ex =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"check UNIQUE_EXTRACT_NEEDLE_77\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"Look for UNIQUE_EXTRACT_NEEDLE_77\",\"tool_calls\":[{\"id\":\"jex\",\"type\":\"function\",\"function\":{\"name\":\"web_extract\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"jex\",\"content\":" + json::dump(json::Value::make_string(wrapped_raw)) + "}]}";
        mock_npu.clear_requests();
        const auto rex = raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "B"}, {"X-NPU-Debug", "1"}, {"X-Session-Id", "sess_extract_wrap"}}, req_ex);
        assert(rex.status == 200);
        assert(mock_npu.count_path("/v1/systemone") == 0);
        const std::string stub_hdr = rex.get_header("X-NPU-Stubs");
        assert(!stub_hdr.empty() && stub_hdr.find(',') == std::string::npos);
        const std::string vault_txt = read_all_file(stub_hdr);
        assert(!vault_txt.empty());
        assert(vault_txt.rfind("{\"results\":", 0) != 0);
        assert(vault_txt.rfind("Section 0:", 0) == 0);
        const auto vault_lines = split_lines_preserve(vault_txt);
        for (const auto& vl : vault_lines) {
            assert(count_utf8_codepoints(strip_line_ending(vl)) <= 1800);
        }
        json::Value sent, sent_env;
        std::string perr;
        assert(json::parse(mock_llm.last_for_path("/v1/chat/completions").body, sent, perr));
        const std::string sent_content = sent.get("messages")->arr_val[2].get_string_or("content");
        assert(sent_content.size() < wrapped_raw.size());
        const UntrustedEnvelope ut = unwrap_untrusted_tool_result(sent_content);
        assert(ut.wrapped);
        assert(ut.prefix.find("<untrusted_tool_result source=\"web_extract\">") != std::string::npos);
        assert(ut.prefix.find("{not json}") != std::string::npos);
        assert(ut.suffix.find("</untrusted_tool_result>") != std::string::npos);
        assert(json::parse(ut.inner, sent_env, perr));
        const std::string pruned_field = sent_env.get("results")->arr_val[0].get_string_or("content");
        assert(pruned_field.find("UNIQUE_EXTRACT_NEEDLE_77") != std::string::npos);
        std::string rebuilt;
        size_t stubs = 0;
        for (const auto& line : split_lines_preserve(pruned_field)) {
            if (line.rfind("[省略 ", 0) != 0) { rebuilt += line; continue; }
            ++stubs;
            assert(line.find(stub_hdr) != std::string::npos);
            const size_t offset = std::strtoull(line.c_str() + line.find("offset=") + 7, nullptr, 10);
            const size_t limit = std::strtoull(line.c_str() + line.find("limit=") + 6, nullptr, 10);
            for (size_t i = offset - 1; i < offset - 1 + limit; ++i) rebuilt += vault_lines[i];
        }
        assert(stubs > 0 && rebuilt == vault_txt);
    }
    std::cout << "[PASS] e2e 12: web_extract untrusted wrapper + 14KB single-line JSON wrap/prune/rebuild\n";

    // 12b. Non-JSON <untrusted_tool_result> that falls back unpruned (kept_mid == 0) MUST keep outer tags intact.
    {
        std::string nonrep;
        for (int i = 0; i < 80; ++i) {
            std::string uniq;
            for (int c = 0; c < 6; ++c) uniq.push_back(static_cast<char>('A' + ((i * 7 + c * 3) % 26)));
            nonrep += uniq + " entry_" + std::string(45, static_cast<char>('a' + (i % 26))) + "\n";
        }
        const std::string wrapped_plain =
            "<untrusted_tool_result source=\"custom_tool\">\n" +
            nonrep +
            "</untrusted_tool_result>";
        const std::string req_fb =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"summarize\"},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"fb1\",\"type\":\"function\",\"function\":{\"name\":\"custom_tool\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"fb1\",\"content\":" + json::dump(json::Value::make_string(wrapped_plain)) + "}]}";
        mock_npu.clear_requests();
        mock_llm.clear_requests();
        const auto rfb = raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "B"}, {"X-Session-Id", "sess_untrusted_fb"}}, req_fb);
        assert(rfb.status == 200);
        assert(mock_npu.count_path("/v1/systemone") == 0);
        json::Value sent;
        std::string perr;
        assert(json::parse(mock_llm.last_for_path("/v1/chat/completions").body, sent, perr));
        assert(sent.get("messages")->arr_val[2].get_string_or("content") == wrapped_plain);
    }
    std::cout << "[PASS] e2e 12b: non-JSON untrusted wrapper preserved on unpruned fallback\n";

    // 13. <untrusted_tool_result source="web_search"> + 16-item data.web[] JSON with short snippets (<600 chars):
    //     item-level pruning keeps needle, preserves outer tags & valid JSON, emits _items_ path <= 1800 cps.
    {
        json::Value web_arr = json::Value::make_array();
        for (int i = 0; i < 16; ++i) {
            json::Value item = json::Value::make_object();
            item.set("title", json::Value::make_string("Result " + std::to_string(i)));
            item.set("url", json::Value::make_string("https://example.invalid/" + std::to_string(i)));
            std::string desc = "Routine search snippet summarizing standard documentation entry " + std::to_string(i) +
                               " with repeated boilerplate description text for ranking comparison. ";
            desc += std::string(300, 'a');
            if (i == 9) desc = "NEEDLE_WEB_ITEM_9: exact specification record found for target query. " + desc.substr(0, 320);
            assert(desc.size() < 600);
            item.set("description", json::Value::make_string(desc));
            web_arr.arr_val.push_back(std::move(item));
        }
        json::Value data_obj = json::Value::make_object();
        data_obj.set("web", std::move(web_arr));
        json::Value env = json::Value::make_object();
        env.set("data", std::move(data_obj));
        const std::string wrapped_ws =
            "<untrusted_tool_result source=\"web_search\">\n" +
            json::dump(env) +
            "\n</untrusted_tool_result>";
        const std::string req_ws =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"find NEEDLE_WEB_ITEM_9\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"Look for NEEDLE_WEB_ITEM_9\",\"tool_calls\":[{\"id\":\"ws1\",\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"NEEDLE_WEB_ITEM_9\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"ws1\",\"content\":" + json::dump(json::Value::make_string(wrapped_ws)) + "}]}";
        mock_npu.clear_requests();
        const auto rws = raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "B"}, {"X-NPU-Debug", "1"}, {"X-Session-Id", "sess_ws_items"}}, req_ws);
        assert(rws.status == 200);
        assert(mock_npu.count_path("/v1/systemone") == 0);
        const std::string ws_stub = rws.get_header("X-NPU-Stubs");
        assert(ws_stub.find("ws1_items_") != std::string::npos);
        const std::string ws_vault = read_all_file(ws_stub);
        assert(!ws_vault.empty());
        for (const auto& vl : split_lines_preserve(ws_vault)) {
            assert(count_utf8_codepoints(strip_line_ending(vl)) <= 1800);
        }
        json::Value sent, sent_env;
        std::string perr;
        assert(json::parse(mock_llm.last_for_path("/v1/chat/completions").body, sent, perr));
        const std::string sent_content = sent.get("messages")->arr_val[2].get_string_or("content");
        assert(sent_content.size() < wrapped_ws.size());
        const UntrustedEnvelope ut = unwrap_untrusted_tool_result(sent_content);
        assert(ut.wrapped);
        assert(ut.prefix.find("<untrusted_tool_result source=\"web_search\">") != std::string::npos);
        assert(ut.suffix.find("</untrusted_tool_result>") != std::string::npos);
        assert(json::parse(ut.inner, sent_env, perr));
        assert(ut.inner.find("NEEDLE_WEB_ITEM_9") != std::string::npos);
        assert(ut.inner.find("\"omitted\":") != std::string::npos);
        assert(sent_env.get("data")->get("web")->arr_val.size() < 16);
    }
    std::cout << "[PASS] e2e 13: web_search 16-item data.web[] pruning + _items_ vault\n";

    // 14. reasoning_effort="none" and "off" auto-disable T1 diff under D:t0,t1.
    for (const char* eff : {"none", "off"}) {
        const std::string sess = std::string("sess_re_") + eff;
        const std::string turn1 =
            "{\"model\":\"qwen4\",\"messages\":["
            "{\"role\":\"user\",\"content\":\"run\"},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"re1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"re1\",\"content\":" + json::dump(json::Value::make_string(run1)) + "}"
            "],\"reasoning_effort\":\"" + eff + "\",\"stream\":false}";
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-Session-Id", sess}}, turn1).status == 200);
        const std::string turn2 =
            "{\"model\":\"qwen4\",\"messages\":["
            "{\"role\":\"user\",\"content\":\"run\"},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"re1\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"re1\",\"content\":" + json::dump(json::Value::make_string(run1)) + "},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"re2\",\"type\":\"function\",\"function\":{\"name\":\"terminal\",\"arguments\":\"{\\\"command\\\":\\\"pytest\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"re2\",\"content\":" + json::dump(json::Value::make_string(run2)) + "}"
            "],\"reasoning_effort\":\"" + eff + "\",\"stream\":false}";
        mock_llm.clear_requests();
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t1"}, {"X-Session-Id", sess}}, turn2).status == 200);
        assert(mock_llm.last_for_path("/v1/chat/completions").body.find(kDiffMarkerPrefix) == std::string::npos);
    }
    std::cout << "[PASS] e2e 14: reasoning_effort=none/off disables T1 diff\n";

    // 15. X-NPU-Watch-End-Message: default "none" never injects; "auto" injects ONLY in active mode (JA/EN),
    //     never in shadow mode, and preserves caller-supplied reasoning_budget_message.
    {
        const std::string wreq_jp =
            "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"1+1を計算してください\"}],\"stream\":false}";
        const std::string wreq_custom =
            "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"solve 1+1\"}],"
            "\"reasoning_budget_message\":\"caller-supplied\",\"stream\":false}";

        // Default none in active -> NOT injected
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_active"},
             {"X-NPU-Watch-Step-Tokens", "1"}, {"X-Session-Id", "sess_bm_default"}}, wreq).status == 200);
        { std::lock_guard<std::mutex> lock(ctrl_mu); assert(!last_has_budget_msg); }

        // auto in shadow -> NOT injected
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_shadow"},
             {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-End-Message", "auto"},
             {"X-Session-Id", "sess_bm_shadow"}}, wreq).status == 200);
        { std::lock_guard<std::mutex> lock(ctrl_mu); assert(!last_has_budget_msg); }

        // auto in active (EN) -> kWatchEndMessageEn
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_active"},
             {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-End-Message", "auto"},
             {"X-Session-Id", "sess_bm_en"}}, wreq).status == 200);
        { std::lock_guard<std::mutex> lock(ctrl_mu); assert(last_has_budget_msg && last_budget_msg == kWatchEndMessageEn); }

        // auto in active (JP) -> kWatchEndMessageJa
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_active"},
             {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-End-Message", "auto"},
             {"X-Session-Id", "sess_bm_jp"}}, wreq_jp).status == 200);
        { std::lock_guard<std::mutex> lock(ctrl_mu); assert(last_has_budget_msg && last_budget_msg == kWatchEndMessageJa); }

        // caller-supplied value preserved
        assert(raw_http_request(gw_port, "POST", "/v1/chat/completions",
            {{"X-NPU-Arm", "D"}, {"X-NPU-Stages", "t0,t5_active"},
             {"X-NPU-Watch-Step-Tokens", "1"}, {"X-NPU-Watch-End-Message", "auto"},
             {"X-Session-Id", "sess_bm_custom"}}, wreq_custom).status == 200);
        { std::lock_guard<std::mutex> lock(ctrl_mu); assert(last_has_budget_msg && last_budget_msg == "caller-supplied"); }
    }
    std::cout << "[PASS] e2e 15: reasoning_budget_message opt-in active-only injection (JA/EN/shadow/default)\n";

    // Cleanup gateway child & mock servers.
    ::kill(pid, SIGTERM);
    int status = 0;
    ::waitpid(pid, &status, 0);
    mock_llm.stop_server();
    mock_npu.stop_server();
    rm_rf(state_dir);
}

static void test_unit_sketch_and_stub() {
    // 1. Pre-Sketch compresses cnt>=4 identical-pattern lines while preserving numeric spikes,
    //    constant-field flips (status=500 vs 200), AND rare non-repetitive lines 100%!
    std::string raw;
    for (int i = 1; i <= 50; ++i) {
        if (i == 22) {
            raw += "INFO req status=200 latency_ms=9842 ok\n";
        } else if (i == 35) {
            raw += "INFO req status=500 latency_ms=12 ok\n";
        } else if (i == 41) {
            raw += "SPECIAL_RARE_EVENT code=X99\n";
        } else {
            raw += "INFO req status=200 latency_ms=" + std::to_string(10 + (i % 5)) + " ok\n";
        }
    }
    const std::string sketched = sketch_span_for_npu(raw);
    assert(sketched.size() * 2 < raw.size());
    assert(sketched.find("latency_ms=9842") != std::string::npos);
    assert(sketched.find("status=500") != std::string::npos);
    assert(sketched.find("SPECIAL_RARE_EVENT code=X99") != std::string::npos);
    assert(sketched.find("more identical-pattern lines") != std::string::npos);

    // 2. Honest T2 stub wording: strict uniform vs numeric-outlier vs mixed.
    auto uniform_lines = split_lines_preserve(make_big_log(20));
    const auto uinfo = summarize_block_template_info(uniform_lines, 0, uniform_lines.size());
    assert(uinfo.is_strict_uniform());

    auto outlier_lines = split_lines_preserve(make_big_log(20, 10, "10 INFO worker=00 heartbeat status=ok elapsed_ms=9842"));
    const auto oinfo = summarize_block_template_info(outlier_lines, 0, outlier_lines.size());
    assert(!oinfo.is_strict_uniform() && oinfo.has_num_outlier);

    PruneConfig pcfg;
    pcfg.header_keep_lines = 2;
    pcfg.tail_keep_lines = 2;
    const auto sp_u = split_into_spans(make_big_log(20), pcfg, false);
    std::vector<bool> keep_u(sp_u.size(), false);
    keep_u.front() = true;
    keep_u.back() = true;
    size_t kept = 0;
    std::vector<OmittedRange> om;
    const std::string stub_u = reconstruct_text(sp_u, uniform_lines, keep_u, true, "/tmp/x.txt", kept, om);
    assert(stub_u.find("行が同一定型「") != std::string::npos);
    assert(stub_u.find("不足時のみ全文: /tmp/x.txt を offset=") != std::string::npos);

    const std::string stub_o = reconstruct_text(sp_u, outlier_lines, keep_u, true, "/tmp/x.txt", kept, om);
    assert(stub_o.find("主に「") != std::string::npos);
    assert(stub_o.find("必要時のみ全文: /tmp/x.txt を offset=") != std::string::npos);

    // 3. Relative-peak min_p floor blocks pure-noise rescue (0.0307 < 0.05) in Arm D,
    //    while preserving real peak (0.085 >= 0.05) and v31 compat (min_p=1e-6).
    const std::vector<size_t> u_idx = {0, 1, 2, 3, 4};
    std::unordered_map<size_t, double> pure_noise = {{0, 0.010}, {1, 0.011}, {2, 0.012}, {3, 0.0307}, {4, 0.015}};
    std::vector<bool> keep_d(5, false), keep_c(5, false);
    assert(apply_contrast_relative_peak(u_idx, pure_noise, 2, 1.65, keep_d, 0.05) == 0);
    assert(apply_contrast_relative_peak(u_idx, pure_noise, 2, 1.65, keep_c, 1e-6) == 1 && keep_c[3]);
    std::unordered_map<size_t, double> real_peak = {{0, 0.010}, {1, 0.012}, {2, 0.015}, {3, 0.085}, {4, 0.011}};
    std::vector<bool> keep_p(5, false);
    assert(apply_contrast_relative_peak(u_idx, real_peak, 2, 1.65, keep_p, 0.05) == 1 && keep_p[3]);
    std::cout << "[PASS] test_unit_sketch_and_stub\n";
}

static void test_unit_v32_1_helpers() {
    assert(is_protected_instruction_tool("skill_view"));
    assert(is_protected_instruction_tool("TOOL_DESCRIBE"));
    assert(is_protected_instruction_tool("ns.skills_list"));
    assert(is_protected_instruction_tool("pkg:skill_manage"));
    assert(is_protected_instruction_tool("tools/skill_view"));
    assert(!is_protected_instruction_tool("terminal"));
    assert(!is_protected_instruction_tool("web_search"));
    assert(!is_protected_instruction_tool("read_file"));

    const std::string adv =
        "<untrusted_tool_result source=\"web_extract\">\n"
        "Note: brace {in preamble} is not JSON start.\n"
        "{\"results\":[{\"content\":\"hello\"}]}\n"
        "</untrusted_tool_result>";
    const UntrustedEnvelope ut = unwrap_untrusted_tool_result(adv);
    assert(ut.wrapped);
    assert(ut.prefix + ut.inner + ut.suffix == adv);
    assert(ut.inner == "{\"results\":[{\"content\":\"hello\"}]}");

    const std::string plain = "plain tool output";
    const UntrustedEnvelope ut_plain = unwrap_untrusted_tool_result(plain);
    assert(!ut_plain.wrapped && ut_plain.inner == plain);

    const std::string short_line = "short line\n";
    bool did_wrap = true;
    assert(wrap_long_lines_utf8(short_line, 1800, 320, &did_wrap) == short_line);
    assert(!did_wrap);

    std::string long_jp;
    for (int i = 0; i < 300; ++i) long_jp += "これは長い日本語テスト文章です。";
    const std::string wrapped_jp = wrap_long_lines_utf8(long_jp, 1800, 320, &did_wrap);
    assert(did_wrap);
    std::string stripped_back;
    for (const auto& l : split_lines_preserve(wrapped_jp)) {
        const std::string no_eol = strip_line_ending(l);
        assert(count_utf8_codepoints(no_eol) <= 1800);
        stripped_back += no_eol;
    }
    assert(stripped_back == long_jp);

    // Trailing punctuation exactly at end of wrapped final chunk must not insert a blank line.
    const std::string edge_punct = std::string(1500, 'x') + " " + std::string(350, 'y') + ".";
    const std::string wrapped_edge = wrap_long_lines_utf8(edge_punct, 1800, 320, &did_wrap);
    assert(did_wrap);
    assert(!wrapped_edge.empty() && wrapped_edge.back() == '.');
    std::string edge_back;
    for (const auto& l : split_lines_preserve(wrapped_edge)) edge_back += strip_line_ending(l);
    assert(edge_back == edge_punct);

    assert(resolve_watch_end_message("none", "hello").empty());
    assert(resolve_watch_end_message("off", "こんにちは").empty());
    assert(resolve_watch_end_message("", "hello").empty());
    assert(resolve_watch_end_message("auto", "Please explain this") == kWatchEndMessageEn);
    assert(resolve_watch_end_message("auto", "これを説明してください") == kWatchEndMessageJa);
    assert(resolve_watch_end_message("Stop now.", "hello") == "Stop now.");
    std::cout << "[PASS] test_unit_v32_1_helpers\n";
}

int main() {
    test_unit_sha256();
    test_unit_utils_and_sanitize();
    test_unit_t1_base();
    test_unit_diff_lines_random();
    test_unit_t0_store_perms_and_retention();
    test_unit_t1_diff();
    test_unit_t4_threshold_table_and_cal();
    test_unit_t3_anchor_priority_and_no_kja_fatal();
    test_unit_sketch_and_stub();
    test_unit_v32_1_helpers();
    test_e2e_gateway_server();
    std::cout << "ALL test_gateway PASS\n";
    return 0;
}
