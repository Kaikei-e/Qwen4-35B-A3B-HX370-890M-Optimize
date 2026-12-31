#!/usr/bin/env python3
"""ABBA (>=5 repeats) Benchmark Harness for Qwen4-35B-A3B on llama-server.

Measures:
  P1: Agent 1-turn latency = TTFT + gen_tokens / tok_s for
      (a) 10K new prompt (cold) and (b) 10K cached + 1K append (records prompt_n & cache_n).
  P2/P3: jp_greedy, jp_thinkoff, code_greedy, code_thinkoff, tool_call.
Reports median and [min, max] for tok/s, cyc/s, and accepted_tokens/cycle plus SHA256 text match.

SECURITY NOTICE:
  `--cmd-a` and `--cmd-b` execute shell commands via `subprocess.check_call(..., shell=True)`.
  Pass only trusted local commands.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8080"
JA_PROMPT = "新幹線のブレーキシステムが回生ブレーキと空気ブレーキをどのように使い分けているか、仕組みと安全設計を分かりやすく説明してください。"
CODE_PROMPT = "Write a Python module implementing a bounded thread-safe token-bucket rate limiter with type hints, docstrings, and a compact unit test function. Output only code."
TOOLS = [
    {"type": "function", "function": {
        "name": n, "description": d,
        "parameters": {"type": "object", "properties": {k: {"type": "string"}}, "required": [k]},
    }}
    for n, d, k in [
        ("read_file", "Read file contents.", "path"),
        ("search_code", "Search code pattern.", "pattern"),
        ("run_tests", "Execute test suite.", "target"),
    ]
]


def scrape_metrics(url):
    try:
        txt = urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10).read().decode("utf-8", "replace")
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^(llamacpp:)?(spec_decode_num_drafts_total|spec_decode_num_accepted_tokens_total)\S*\s+([0-9.eE+-]+)", line)
        if m:
            out[m.group(2)] = out.get(m.group(2), 0.0) + float(m.group(3))
    return out


def make_10k_sys():
    tools = [{"type": "function", "function": {
        "name": f"ops_tool_{i:02d}_{['inspect', 'update', 'query', 'verify', 'archive', 'diff', 'stat', 'lint'][i % 8]}",
        "description": f"Enterprise operational tool {i} providing deterministic structured access to subsystem shard {i % 16}. Always validate inputs, check idempotency keys, preserve audit logs, and return concise JSON summaries.",
        "parameters": {"type": "object", "properties": {
            "resource": {"type": "string", "description": "Canonical resource identifier or path."},
            "filter": {"type": "string", "description": "Optional structured filter expression."},
            "dry_run": {"type": "boolean", "description": "Validate without mutating state."},
            "limit": {"type": "integer", "description": "Maximum records returned per call (default 100)."},
        }, "required": ["resource"]},
    }} for i in range(35)]
    rules = "\n".join(
        f"- Policy {i:03d}: Before mutating component {i % 17}, verify schema version, confirm rollback target, inspect recent telemetry metrics, and keep changes minimal and auditable."
        for i in range(50)
    )
    return "You are an autonomous engineering assistant. Follow every policy strictly.\n" + rules + "\n\nTool registry (JSON):\n" + json.dumps(tools, indent=1)


def make_1k_append():
    lines = [
        f"[TELEMETRY {i:03d}] node=worker-{i % 8:02d} region=ap-northeast-1 latency_p95_ms={11.5 + (i % 9) * 1.3:.1f} queue_depth={i % 6} rss_mb={420 + i * 7} status=nominal note=periodic health snapshot collected cleanly"
        for i in range(18)
    ]
    return "Below is the latest appended cluster snapshot:\n" + "\n".join(lines) + "\nSummarize the three highest-risk signals in 3 concise bullets."


def post_sse(url, payload, extra, timeout=600):
    b = dict(payload)
    b.update(extra)
    b["stream"] = True
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    m0 = scrape_metrics(url)
    t0 = time.perf_counter()
    ttft_ms = None
    cc, rc, tcs, tm, fin = [], [], {}, {}, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data: ") or ln == "data: [DONE]":
                continue
            try:
                ck = json.loads(ln[6:])
            except Exception:
                continue
            if ck.get("timings"):
                tm = ck["timings"]
            cs = ck.get("choices") or []
            if not cs:
                continue
            if cs[0].get("finish_reason"):
                fin = cs[0]["finish_reason"]
            d = cs[0].get("delta") or {}
            if (d.get("reasoning_content") or d.get("content") or d.get("tool_calls")) and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if d.get("reasoning_content"):
                rc.append(d["reasoning_content"])
            if d.get("content"):
                cc.append(d["content"])
            for tc in d.get("tool_calls") or []:
                s = tcs.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                s["name"] += fn.get("name", "")
                s["arguments"] += fn.get("arguments", "")
    wall_s = time.perf_counter() - t0
    m1 = scrape_metrics(url)
    pn = int(tm.get("prompt_n") or 0)
    cn = int(tm.get("cache_n") or 0)
    gn = int(tm.get("predicted_n") or 0)
    dn = int(tm.get("draft_n") or 0)
    da = int(tm.get("draft_n_accepted") or 0)
    tg_tps = float(tm.get("predicted_per_second") or 0.0)
    pp_tps = float(tm.get("prompt_per_second") or 0.0)
    d_drafts = m1.get("spec_decode_num_drafts_total", 0.0) - m0.get("spec_decode_num_drafts_total", 0.0)
    d_acc_m = m1.get("spec_decode_num_accepted_tokens_total", 0.0) - m0.get("spec_decode_num_accepted_tokens_total", 0.0)
    cycles = d_drafts if d_drafts > 0 else float(max(1, gn - da))
    acc_used = d_acc_m if d_drafts > 0 else float(da)
    acc_per_cyc = acc_used / max(1.0, cycles)
    eval_ms = float(tm.get("predicted_ms") or ((gn / tg_tps * 1000.0) if tg_tps > 0 else 0.0))
    cyc_per_s = (cycles / (eval_ms / 1000.0)) if eval_ms > 0 else 0.0
    ttft_s = (ttft_ms or 0.0) / 1000.0
    turn_lat_s = ttft_s + (gn / tg_tps if tg_tps > 0 else 0.0)
    txt = "".join(rc) + "||" + "".join(cc) + "||" + json.dumps([tcs[k] for k in sorted(tcs)], sort_keys=True)
    return {
        "prompt_n": pn, "cache_n": cn, "pp_tps": round(pp_tps, 1),
        "ttft_ms": round(ttft_ms or 0.0, 1), "gen_tokens": gn,
        "tok_s": round(tg_tps, 2), "cyc_s": round(cyc_per_s, 3),
        "acc_per_cyc": round(acc_per_cyc, 3), "mean_len": round(1.0 + acc_per_cyc, 3),
        "turn_latency_s": round(turn_lat_s, 3), "wall_s": round(wall_s, 3),
        "draft_n": dn, "draft_acc": da, "cycles_src": "metrics" if d_drafts > 0 else "timings",
        "finish": fin, "text_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
    }, "".join(cc)


def run_suite_once(url, model, cases, max_tokens, extra, sys10k, app1k, salt):
    out = {}
    base = {"model": model, "temperature": 0.0, "seed": 7, "presence_penalty": 0.0, "frequency_penalty": 0.0}
    if "jp_greedy" in cases:
        out["jp_greedy"], _ = post_sse(url, {**base, "messages": [{"role": "user", "content": JA_PROMPT}], "max_tokens": max_tokens}, extra)
    if "jp_thinkoff" in cases:
        out["jp_thinkoff"], _ = post_sse(url, {**base, "messages": [{"role": "user", "content": JA_PROMPT}], "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}, extra)
    if "code_greedy" in cases:
        out["code_greedy"], _ = post_sse(url, {**base, "messages": [{"role": "user", "content": CODE_PROMPT}], "max_tokens": max_tokens}, extra)
    if "code_thinkoff" in cases:
        out["code_thinkoff"], _ = post_sse(url, {**base, "messages": [{"role": "user", "content": CODE_PROMPT}], "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}, extra)
    if "tool_call" in cases:
        out["tool_call"], _ = post_sse(url, {**base, "messages": [{"role": "system", "content": "Use tools when needed."}, {"role": "user", "content": "tests/ 配下のテストを実行してください。"}], "max_tokens": min(max_tokens, 400), "tools": TOOLS}, extra)
    if "agent_10k_cold" in cases or "agent_10k_cached_1k" in cases:
        msgs = [{"role": "system", "content": f"[RUN_SALT={salt}]\n" + sys10k},
                {"role": "user", "content": "Identify 3 key safety policies from the registry above in 3 bullets."}]
        r1, c1 = post_sse(url, {**base, "messages": msgs, "max_tokens": 200, "cache_prompt": True}, extra)
        if "agent_10k_cold" in cases:
            r1["size_ok"] = (r1["prompt_n"] >= 9500)
            out["agent_10k_cold"] = r1
        if "agent_10k_cached_1k" in cases:
            msgs2 = msgs + [{"role": "assistant", "content": c1 or "Policies verified."},
                            {"role": "user", "content": app1k}]
            r2, _ = post_sse(url, {**base, "messages": msgs2, "max_tokens": 200, "cache_prompt": True}, extra)
            r2["size_ok"] = (r2["cache_n"] >= 9500 and r2["prompt_n"] >= 900)
            out["agent_10k_cached_1k"] = r2
    return out


def med_range(vals):
    return [round(statistics.median(vals), 3), round(min(vals), 3), round(max(vals), 3)]


def ranges_overlap(a, b):
    return max(a[1], b[1]) <= min(a[2], b[2])


def main():
    ap = argparse.ArgumentParser(description="ABBA (>=5 repeats) benchmark harness for llama-server.")
    ap.add_argument("--label-a", required=True)
    ap.add_argument("--url-a", default=DEFAULT_URL)
    ap.add_argument("--extra-a", default="{}")
    ap.add_argument("--cmd-a", default="", help="Trusted local shell command executed via shell=True before each Arm A run")
    ap.add_argument("--label-b", default="")
    ap.add_argument("--url-b", default=DEFAULT_URL)
    ap.add_argument("--extra-b", default="{}")
    ap.add_argument("--cmd-b", default="", help="Trusted local shell command executed via shell=True before each Arm B run")
    ap.add_argument("--repeats", type=int, default=5, help="Runs per condition (minimum 5)")
    ap.add_argument("--cases", default="agent_10k_cold,agent_10k_cached_1k,jp_greedy,jp_thinkoff,code_greedy,code_thinkoff,tool_call")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        s = make_10k_sys()
        ap1 = make_1k_append()
        assert len(s) >= 28000 and len(ap1) >= 2500, (len(s), len(ap1))
        assert ranges_overlap([10, 9, 11], [11.5, 10.5, 12.5]) and not ranges_overlap([10, 9, 10.2], [11.5, 11.0, 12.0])
        print(f"SELF-TEST PASS (sys10k_chars={len(s)}, app1k_chars={len(ap1)}, overlap_fn=OK)")
        return

    assert a.repeats >= 5, "Requires >= 5 repeats per condition for ABBA range comparison."
    cases = [c.strip() for c in a.cases.split(",") if c.strip()]
    extra_a, extra_b = json.loads(a.extra_a), json.loads(a.extra_b)
    sys10k, app1k = make_10k_sys(), make_1k_append()

    if a.label_b:
        order = []
        for k in range(a.repeats):
            order.extend(["A", "B"] if k % 2 == 0 else ["B", "A"])
    else:
        order = ["A"] * a.repeats

    conds = {
        "A": {"label": a.label_a, "url": a.url_a, "extra": extra_a, "cmd": a.cmd_a},
        "B": {"label": a.label_b, "url": a.url_b, "extra": extra_b, "cmd": a.cmd_b},
    }
    raw = {"A": [], "B": []}
    for step, key in enumerate(order):
        cfg = conds[key]
        if cfg["cmd"]:
            subprocess.check_call(cfg["cmd"], shell=True)
        props = json.loads(urllib.request.urlopen(cfg["url"].rstrip("/") + "/props", timeout=15).read())
        model = props.get("model_alias") or "qwen4-35b-a3b"
        salt = f"{key}_{step}_{int(time.time())}"
        res = run_suite_once(cfg["url"], model, cases, a.max_tokens, cfg["extra"], sys10k, app1k, salt)
        raw[key].append(res)
        print(f"[{step + 1}/{len(order)}] {key} ({cfg['label']}): " + " | ".join(f"{k}:{v['tok_s']}t/s/{v['cyc_s']}c/s/acc={v['acc_per_cyc']}" for k, v in res.items()), flush=True)

    summary = {"order": order, "cases": {}, "label_a": a.label_a, "label_b": a.label_b}
    for c in cases:
        entry = {}
        for key in ("A", "B"):
            if not raw[key]:
                continue
            rs = [x[c] for x in raw[key]]
            entry[key] = {
                "pp_tps": med_range([z["pp_tps"] for z in rs]),
                "tok_s": med_range([z["tok_s"] for z in rs]),
                "cyc_s": med_range([z["cyc_s"] for z in rs]),
                "acc_per_cyc": med_range([z["acc_per_cyc"] for z in rs]),
                "turn_latency_s": med_range([z["turn_latency_s"] for z in rs]),
                "ttft_ms": med_range([z["ttft_ms"] for z in rs]),
                "prompt_n": med_range([z["prompt_n"] for z in rs]),
                "cache_n": med_range([z["cache_n"] for z in rs]),
                "sha256_unique": sorted(set(z["text_sha256"] for z in rs)),
            }
        if "B" in entry:
            entry["text_match_AB"] = (entry["A"]["sha256_unique"] == entry["B"]["sha256_unique"])
            entry["tok_s_verdict"] = "no_diff" if ranges_overlap(entry["A"]["tok_s"], entry["B"]["tok_s"]) else f"{((entry['B']['tok_s'][0] / max(1e-9, entry['A']['tok_s'][0])) - 1) * 100:+.2f}%"
            entry["cyc_s_verdict"] = "no_diff" if ranges_overlap(entry["A"]["cyc_s"], entry["B"]["cyc_s"]) else f"{((entry['B']['cyc_s'][0] / max(1e-9, entry['A']['cyc_s'][0])) - 1) * 100:+.2f}%"
            entry["lat_verdict"] = "no_diff" if ranges_overlap(entry["A"]["turn_latency_s"], entry["B"]["turn_latency_s"]) else f"{((entry['B']['turn_latency_s'][0] / max(1e-9, entry['A']['turn_latency_s'][0])) - 1) * 100:+.2f}%"
        summary["cases"][c] = entry

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "raw": raw}, f, ensure_ascii=False, indent=2)
    print(f"\n=== ABBA SUMMARY saved to {a.out} ===")
    for c, e in summary["cases"].items():
        A = e["A"]
        print(f"  {c:20s} A: tok/s={A['tok_s']} cyc/s={A['cyc_s']} acc/c={A['acc_per_cyc']} lat={A['turn_latency_s']}s pp={A['prompt_n'][0]:.0f}/cache={A['cache_n'][0]:.0f}")
        if "B" in e:
            B = e["B"]
            print(f"  {'':20s} B: tok/s={B['tok_s']} cyc/s={B['cyc_s']} acc/c={B['acc_per_cyc']} lat={B['turn_latency_s']}s pp={B['prompt_n'][0]:.0f}/cache={B['cache_n'][0]:.0f} | match={e['text_match_AB']} | tok={e['tok_s_verdict']} cyc={e['cyc_s_verdict']} lat={e['lat_verdict']}")


if __name__ == "__main__":
    main()
