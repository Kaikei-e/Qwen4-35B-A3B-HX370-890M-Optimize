// Original C++17 NPU Hybrid Gateway component — MIT License.
#include <arpa/inet.h>
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "http_client.hpp"
#include "mini_json.hpp"
#include "pruner.hpp"
#include "sha256.hpp"

using namespace qwen4::npu;

static void test_sha256() {
    assert(Sha256::hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(Sha256::hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // Padding boundaries: 55 bytes fit one final block, 56 and 64 need another.
    assert(Sha256::hex(std::string(55, 'a')) == "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    assert(Sha256::hex(std::string(56, 'a')) == "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    assert(Sha256::hex(std::string(64, 'a')) == "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
}

static void test_json_utf8_roundtrip() {
    const std::string src =
        "{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
        "\"content\":\"エラー発生: テスト失敗\\n\\tline=2 絵文字=🚀\","
        "\"temperature\":0.70,\"max_tokens\":512,\"stream\":true,\"extra\":null}";
    json::Value v;
    std::string err;
    assert(json::parse(src, v, err));
    assert(v.is_object());
    assert(v.get_string_or("role") == "tool");
    assert(v.get("temperature")->num_raw == "0.70");
    // Insertion order preserved!
    const std::string dumped = json::dump(v);
    json::Value v2;
    assert(json::parse(dumped, v2, err));
    assert(v2.get_string_or("content") == v.get_string_or("content"));
    assert(v2.get("temperature")->num_raw == "0.70");
    // Surrogate pair decoding.
    json::Value v3;
    assert(json::parse("{\"e\":\"\\uD83D\\uDE80\"}", v3, err));
    assert(v3.get_string_or("e") == "🚀");
}

static void test_force_keep_and_split() {
    std::string log;
    for (int i = 1; i <= 100; ++i) {
        if (i == 42) {
            log += "ERROR: build failed on target foo\n";
        } else if (i == 63) {
            log += "警告: タイムアウトが発生しました\n";
        } else {
            log += "INFO progress line " + std::to_string(i) + " routine ok\n";
        }
    }
    PruneConfig cfg;
    cfg.header_keep_lines = 5;
    cfg.tail_keep_lines = 10;
    cfg.max_uncertain_spans = 16;

    const auto spans = split_into_spans(log, cfg);
    assert(!spans.empty());
    assert(spans.front().force_reason == "header");
    assert(spans.back().force_reason == "tail");

    bool saw_en_err = false, saw_ja_warn = false;
    for (const auto& sp : spans) {
        if (sp.text.find("ERROR: build failed") != std::string::npos) {
            assert(sp.force_keep);
            saw_en_err = true;
        }
        if (sp.text.find("警告: タイムアウト") != std::string::npos) {
            assert(sp.force_keep);
            saw_ja_warn = true;
        }
    }
    assert(saw_en_err && saw_ja_warn);
}

static void test_systemone_d1_3b_schema() {
    PruneConfig cfg;
    cfg.max_uncertain_spans = 14; // piggyback mode leaves 2 slots for router heads!
    cfg.model_tag = "d1:3b";
    std::string raw;
    for (int i = 0; i < 60; ++i) raw += "INFO routine log line " + std::to_string(i) + "\n";

    const auto spans = split_into_spans(raw, cfg);
    std::vector<size_t> uncertain;
    for (const auto& sp : spans) if (!sp.force_keep) uncertain.push_back(sp.index);
    assert(!uncertain.empty() && uncertain.size() <= 14);

    std::vector<std::string> qnames;
    const std::string payload = build_systemone_payload(spans, uncertain, "find failure", cfg, true, qnames);
    json::Value v;
    std::string err;
    assert(json::parse(payload, v, err));
    // Verify STRICT d1:3b allowed keys ONLY (no score_readout / abstain_below / set_size!).
    assert(v.get("score_readout") == nullptr);
    assert(v.get("abstain_below") == nullptr);
    assert(v.get("set_size") == nullptr);
    assert(v.get("state") != nullptr && v.get("state")->is_string());
    assert(v.get("questions") != nullptr && v.get("questions")->is_object());
    assert(v.get("questions")->obj_val.size() <= 16);
    assert(v.get("questions")->obj_val.size() == uncertain.size() + 2);
}

static void test_immutable_cache_and_fallback_pinning() {
    ImmutablePruneCache cache(4, 1024 * 1024);
    const std::string k = ImmutablePruneCache::make_key("sess1", "tc1", "raw payload");
    cache.put(k, {"RAW_PINNED", 3, 3, true});
    // Attempt to overwrite must be ignored (preserves byte-identical KV prefix!).
    cache.put(k, {"PRUNED_DIFFERENT", 3, 1, false});

    ImmutablePruneCache::Entry out;
    assert(cache.get(k, out));
    assert(out.text == "RAW_PINNED");
    assert(out.was_fallback == true);

    // Reconstruct marker check.
    PruneConfig cfg;
    std::string raw;
    for (int i = 0; i < 40; ++i) raw += "line " + std::to_string(i) + "\n";
    const auto spans = split_into_spans(raw, cfg);
    std::vector<bool> keep(spans.size(), false);
    keep.front() = true;
    keep.back() = true;
    size_t kept = 0;
    const std::string pruned = reconstruct_pruned_text(spans, keep, kept);
    assert(kept == 2);
    assert(pruned.find(kPrunedMarkerPrefix) != std::string::npos);
    assert(pruned.find(kPrunedMarkerSuffix) != std::string::npos);
}

static void test_router_parser() {
    json::Value ans;
    std::string err;
    assert(json::parse(
        "{\"route_effort\":{\"type\":\"choice\",\"choice\":\"lookup\"},"
        "\"route_domain\":{\"type\":\"choice\",\"choice\":\"code_json\"}}",
        ans, err));
    RouteDecision rd;
    parse_router_answers(ans, rd);
    assert(rd.ran);
    assert(rd.effort == "lookup" && rd.reasoning_budget == 0);
    assert(rd.domain == "code_json" && rd.spec_n_max == 3 && !rd.jp_guard);
}

static void test_utf8_truncate_and_oom() {
    // Each Japanese char "あ" is 3 bytes in UTF-8: [E3 81 82].
    const std::string jp = "あいうえお"; // 15 bytes
    assert(utf8_truncate(jp, 5) == "あ");   // backs off from mid-char to 3 bytes
    assert(utf8_truncate(jp, 6) == "あい");
    assert(utf8_suffix(jp, 5) == "お");     // advances past continuation bytes
    assert(utf8_suffix(jp, 6) == "えお");

    // Ensure "room" and "zoom" do NOT falsely trigger OOM force-keep!
    assert(check_force_keep("zooming into classroom layout").empty());
    assert(!check_force_keep("kernel oom-killer invoked").empty());
    assert(!check_force_keep("process OOMKilled by cgroup").empty());
}

static void test_chunked_split_eof() {
    // Simulate a server sending chunked final "0\r\n" and closing "\r\n" in two separate TCP writes!
    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(sfd >= 0);
    int one = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0; // ephemeral port
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(sfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(sfd, reinterpret_cast<struct sockaddr*>(&addr), &alen) == 0);
    const int port = ntohs(addr.sin_port);
    assert(::listen(sfd, 1) == 0);

    std::thread srv([sfd]() {
        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd >= 0) {
            char buf[512];
            (void)::recv(cfd, buf, sizeof(buf), 0);
            const char* p1 = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n";
            (void)::send(cfd, p1, std::strlen(p1), MSG_NOSIGNAL);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const char* p2 = "\r\n";
            (void)::send(cfd, p2, std::strlen(p2), MSG_NOSIGNAL);
            ::close(cfd);
        }
        ::close(sfd);
    });

    const auto resp = http::post_json("127.0.0.1", port, "/", "{}", 1000);
    srv.join();
    assert(resp.ok());
    assert(resp.status == 200);
    assert(resp.body == "ok");
}

static void test_template_outlier_isolation() {
    // 100 repetitive JSONL lines with 1 ZERO-keyword structural anomaly at line 52!
    // Must isolate line 52 (+-1 neighbor window = 3 lines) into its own outlier span!
    std::string jsonl;
    for (int i = 0; i < 100; ++i) {
        if (i == 52) {
            jsonl += "{\"id\":" + std::to_string(i) + ",\"currency\":\"JPP\",\"schema\":\"ISO-4217\",\"flag\":true}\n";
        } else {
            jsonl += "{\"id\":" + std::to_string(i) + ",\"amount\":1200,\"currency\":\"USD\",\"ok\":true}\n";
        }
    }
    PruneConfig cfg;
    cfg.header_keep_lines = 5;
    cfg.tail_keep_lines = 10;
    cfg.max_uncertain_spans = 16;
    cfg.template_segment = true;

    const auto spans = split_into_spans(jsonl, cfg);
    bool found_isolated = false;
    size_t mid_spans = 0;
    for (const auto& sp : spans) {
        if (sp.force_reason == "header" || sp.force_reason == "tail") continue;
        ++mid_spans;
        if (sp.text.find("ISO-4217") != std::string::npos) {
            assert(sp.is_outlier);
            assert(sp.end_line - sp.start_line == 3); // rare line + +-1 neighbor context
            assert(!sp.force_keep);                   // still sent to NPU d1 (no keyword cheat!)
            found_isolated = true;
        }
    }
    assert(found_isolated);
    // Large bulk runs should be subdivided across remaining slots up to max_uncertain_spans!
    assert(mid_spans == 16);

    // (a) Repetitive JP "警告"/"例外" bulk must NOT force-keep every span (balanced fallback >=40% rule!).
    std::string jp_bulk;
    for (int i = 0; i < 80; ++i) {
        jp_bulk += "警告: 処理項目_" + std::string(1, static_cast<char>('A' + (i % 26))) +
                   "_詳細_" + std::to_string(i) + " 例外処理完了\n";
    }
    PruneConfig jp_cfg;
    jp_cfg.header_keep_lines = 5;
    jp_cfg.tail_keep_lines = 10;
    jp_cfg.max_uncertain_spans = 16;
    jp_cfg.template_segment = false; // exercise balanced fallback >=40% guard too
    jp_cfg.force_keep = true;
    const auto jp_spans = split_into_spans(jp_bulk, jp_cfg);
    size_t jp_uncertain = 0;
    for (const auto& sp : jp_spans) {
        if (!sp.force_keep) ++jp_uncertain;
    }
    assert(jp_uncertain > 0);

    // (b) force_keep=false disables keyword force-keep while preserving header/tail!
    std::string err_log;
    for (int i = 0; i < 60; ++i) {
        err_log += (i == 30) ? "ERROR: fatal failure\n" : ("line " + std::to_string(i) + "\n");
    }
    PruneConfig no_fk;
    no_fk.header_keep_lines = 5;
    no_fk.tail_keep_lines = 10;
    no_fk.force_keep = false;
    const auto nfk_spans = split_into_spans(err_log, no_fk);
    assert(nfk_spans.front().force_reason == "header");
    assert(nfk_spans.back().force_reason == "tail");
    for (const auto& sp : nfk_spans) {
        if (sp.text.find("ERROR: fatal failure") != std::string::npos) {
            assert(!sp.force_keep);
        }
    }

    // Verify anti-overfit removals ("deadlock", "cve-", JSON warn).
    assert(check_force_keep("sql deadlock detected").empty());
    assert(check_force_keep("CVE-2026-1234 notice").empty());
    assert(check_force_keep("{\"level\":\"warn\",\"msg\":\"slow\"}").empty());
    assert(!check_force_keep("{\"level\":\"error\",\"msg\":\"boom\"}").empty());
}

static void test_contrast_relative_peak() {
    std::vector<size_t> u = {1, 2, 3, 4, 5, 6};
    std::unordered_map<size_t, double> probs = {{1,0.015},{2,0.010},{3,0.017},{4,0.037},{5,0.019},{6,0.014}};
    std::vector<bool> keep(7, false);
    assert(apply_contrast_relative_peak(u, probs, 2, 1.8, keep) == 1 && keep[4] && !keep[5]);
    std::unordered_map<size_t, double> flat = {{1,0.020},{2,0.021},{3,0.019},{4,0.022},{5,0.020},{6,0.021}};
    std::vector<bool> kf(7, false);
    assert(apply_contrast_relative_peak(u, flat, 2, 1.8, kf) == 0);
    std::unordered_map<size_t, double> two = {{1,0.028},{2,0.033},{3,0.044},{4,0.199},{5,0.108},{6,0.049}};
    std::vector<bool> kt(7, false);
    assert(apply_contrast_relative_peak(u, two, 2, 1.8, kt) == 2 && kt[4] && kt[5]);
}

static void test_json_envelope_targets() {
    std::string big_log;
    for (int i = 1; i <= 50; ++i) {
        big_log += std::to_string(i) + "|INFO heartbeat worker=0 status=ok\n";
    }
    // JSON-enveloped read_file / terminal JSON envelope: single-line JSON with escaped \n payload.
    json::Value rf = json::Value::make_object();
    rf.set("content", json::Value::make_string(big_log));
    rf.set("total_lines", json::Value::make_int(50));
    const std::string raw_rf = json::dump(rf);
    assert(starts_with_json_object(raw_rf));
    assert(raw_rf.find('\n') == std::string::npos);

    json::Value parsed_rf;
    std::string err;
    assert(json::parse(raw_rf, parsed_rf, err));
    auto t1 = extract_json_envelope_targets(parsed_rf, 600);
    assert(t1.size() == 1);
    assert(*t1[0] == big_log);
    *t1[0] = "1|head\n[... pruned 40 lines (4 spans) by NPU d1 ...]\n50|tail\n";
    const std::string dumped = json::dump(parsed_rf);
    json::Value reparsed;
    assert(json::parse(dumped, reparsed, err));
    assert(reparsed.get("total_lines")->num_raw == "50");
    assert(dumped.find(kPrunedMarkerPrefix) != std::string::npos);

    // Nested results[0].content (e.g. nested web_extract).
    json::Value web = json::Value::make_object();
    json::Value arr = json::Value::make_array();
    json::Value item = json::Value::make_object();
    item.set("url", json::Value::make_string("https://example.test"));
    item.set("content", json::Value::make_string(big_log));
    arr.arr_val.push_back(std::move(item));
    web.set("results", std::move(arr));
    auto t2 = extract_json_envelope_targets(web, 600);
    assert(t2.size() == 1);
    assert(*t2[0] == big_log);

    // Pretty-printed JSON with short string fields must return empty (plain-text fallback).
    json::Value short_obj;
    assert(json::parse("{\n  \"status\": \"ok\",\n  \"msg\": \"short\"\n}", short_obj, err));
    assert(extract_json_envelope_targets(short_obj, 600).empty());
}

int main() {
    test_sha256();
    test_json_utf8_roundtrip();
    test_force_keep_and_split();
    test_systemone_d1_3b_schema();
    test_immutable_cache_and_fallback_pinning();
    test_router_parser();
    test_utf8_truncate_and_oom();
    test_chunked_split_eof();
    test_template_outlier_isolation();
    test_contrast_relative_peak();
    test_json_envelope_targets();
    std::cout << "ALL test_gateway PASS\n";
    return 0;
}
