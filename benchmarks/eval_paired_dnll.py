#!/usr/bin/env python3
"""Paired dNLL / KLD / SameTop gate — enforces 95% CI UPPER BOUND against quality limits."""
import argparse
import json
import math
import re
import sys

RE_PPL_Q    = re.compile(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)")
RE_PPL_BASE = re.compile(r"Mean PPL\(base\)\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)")
RE_LN_RATIO = re.compile(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*([+-]?[0-9.]+)\s*±\s*([0-9.]+)")
RE_KLD      = re.compile(r"Mean\s+KLD:\s*([0-9.]+)\s*±\s*([0-9.]+)")
RE_RMS_DP   = re.compile(r"RMS Δp\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*%")
RE_SAME_TOP = re.compile(r"Same top p:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*%")
RE_COR      = re.compile(r"Cor\(ln\(PPL\(Q\)\), ln\(PPL\(base\)\)\):\s*([+-]?[0-9.]+)%")
RE_CHUNKS   = re.compile(r"(?:chunks\s*[:=]\s*|over\s+)([0-9]+)(?:\s+chunks)?|\[([0-9]+)/([0-9]+)\]")

GATES_PCT = {"jp": 2.0, "en": 1.5, "code": 1.5}


def parse_kld_log(path, min_tokens=80000, ctx_len=512):
    txt = open(path, encoding="utf-8", errors="replace").read()

    def f(rx):
        m = rx.search(txt)
        return (float(m.group(1)), float(m.group(2))) if m else None

    ln_r = f(RE_LN_RATIO)
    assert ln_r is not None, f"Missing Mean ln(PPL(Q)/PPL(base)) in {path}"
    dnll, se = ln_r
    ci95 = 1.96 * se
    dppl_pct = (math.exp(dnll) - 1.0) * 100.0
    lo_pct = (math.exp(dnll - ci95) - 1.0) * 100.0
    hi_pct = (math.exp(dnll + ci95) - 1.0) * 100.0
    n_tok_est = None
    ms = RE_CHUNKS.findall(txt)
    if ms:
        n_chunks = max(int(a or c) for a, _, c in ms)
        n_tok_est = n_chunks * ctx_len
    return {
        "ppl_q": f(RE_PPL_Q), "ppl_base": f(RE_PPL_BASE),
        "dnll": dnll, "dnll_se": se, "dnll_ci95": [dnll - ci95, dnll + ci95],
        "dppl_pct": dppl_pct, "dppl_ci95_pct": [lo_pct, hi_pct],
        "ci95_half_width_pct": 0.5 * (hi_pct - lo_pct),
        "z_score": dnll / se if se > 0 else 0.0,
        "cor_pct": (float(RE_COR.search(txt).group(1)) if RE_COR.search(txt) else None),
        "kld": f(RE_KLD), "rms_dp_pct": f(RE_RMS_DP), "same_top_pct": f(RE_SAME_TOP),
        "n_tokens_est": n_tok_est,
        "tokens_ok": (n_tok_est is not None and n_tok_est >= min_tokens),
    }


def main():
    ap = argparse.ArgumentParser(description="Grade llama-perplexity --kl-divergence logs using 95% CI upper bound.")
    ap.add_argument("label")
    ap.add_argument("--logs", nargs="+", required=True, help="Pairs corpus=logpath (e.g. jp=jp.log en=en.log code=code.log)")
    ap.add_argument("--min-tokens", type=int, default=80000)
    ap.add_argument("--ctx-len", type=int, default=512)
    ap.add_argument("--allow-underpowered", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res, ok_all = {"label": a.label, "gate_rule": "ci95_upper_bound <= lim", "corpora": {}}, True
    print(f"=== Paired dNLL Gate (95% CI UPPER BOUND): {a.label} ===")
    print(f"{'corpus':6} {'PPL_base':>8} {'PPL_Q':>8} {'dPPL% [95%CI]':>24} {'CI_hi':>7} {'lim':>5} {'KLD':>7} {'SameTop':>8} {'toks':>7} status")
    for item in a.logs:
        corp, lpath = item.split("=", 1)
        m = parse_kld_log(lpath, a.min_tokens, a.ctx_len)
        lim = GATES_PCT.get(corp, 2.0)
        ci_pass = m["dppl_ci95_pct"][1] <= lim
        tok_pass = a.allow_underpowered or m["tokens_ok"]
        passed = ci_pass and tok_pass
        ok_all &= passed
        m["gate_pct"] = lim
        m["ci_pass"] = ci_pass
        m["pass"] = passed
        res["corpora"][corp] = m
        pb = f"{m['ppl_base'][0]:.3f}" if m["ppl_base"] else "-"
        pq = f"{m['ppl_q'][0]:.3f}" if m["ppl_q"] else "-"
        kld = f"{m['kld'][0]:.4f}" if m["kld"] else "-"
        st = f"{m['same_top_pct'][0]:.2f}%" if m["same_top_pct"] else "-"
        tk = str(m["n_tokens_est"]) if m["n_tokens_est"] is not None else "?"
        flag = "PASS" if passed else ("UNDERPOWERED" if not tok_pass else "FAIL_CI_HI")
        print(f"{corp:6} {pb:>8} {pq:>8} {m['dppl_pct']:+6.2f}% [{m['dppl_ci95_pct'][0]:+5.2f},{m['dppl_ci95_pct'][1]:+5.2f}] {m['dppl_ci95_pct'][1]:+6.2f}% {lim:4.1f}% {kld:>7} {st:>8} {tk:>7} {flag}")
    res["pass_all"] = ok_all
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    sys.exit(0 if ok_all else 2)


if __name__ == "__main__":
    main()
