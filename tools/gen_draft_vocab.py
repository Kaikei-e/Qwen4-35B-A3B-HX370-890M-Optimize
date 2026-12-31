#!/usr/bin/env python3
"""Build ACT1 draft-shortlist vocabulary tables (GGML_VK_ACTIVE_ROWS_DRAFT_FILE) for MTP speculative decoding.

Pure Python standard library. Ranks candidate tokens by user-supplied 3-domain corpus
frequencies combined with a smooth BPE merge-order prior, verifying held-out coverage.
Because speculative verification runs against the full target model, the resulting draft
shortlist is mathematically lossless with respect to target output distribution.
"""

import argparse
import collections
import json
import os
import struct
import urllib.request


def tok_ids_http(text, url, add_special=False):
    ids = []
    for i in range(0, len(text), 200_000):
        req = urllib.request.Request(
            url.rstrip("/") + "/tokenize",
            json.dumps({"content": text[i:i + 200_000], "add_special": add_special}).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            ids.extend(int(t) for t in json.loads(r.read())["tokens"])
    return ids


def load_text(path):
    return open(path, encoding="utf-8", errors="ignore").read() if path and os.path.exists(path) else ""


def main():
    ap = argparse.ArgumentParser(description="Build ACT1 DraftShort vocab tables via llama-server /tokenize.")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Running llama-server URL")
    ap.add_argument("--n-vocab", type=int, default=248320, help="Model vocabulary size (248320 for Qwen4-35B-A3B)")
    ap.add_argument("--tune-jp", default="", help="Path to Japanese tuning corpus text")
    ap.add_argument("--tune-en", default="", help="Path to English tuning corpus text")
    ap.add_argument("--tune-code", default="", help="Path to Code tuning corpus text")
    ap.add_argument("--cert-jp", default="", help="Optional held-out Japanese coverage validation text")
    ap.add_argument("--cert-en", default="", help="Optional held-out English coverage validation text")
    ap.add_argument("--cert-code", default="", help="Optional held-out Code coverage validation text")
    ap.add_argument("--target-active", default="", help="Optional ACT1 file to intersect candidate rows with")
    ap.add_argument("--sizes", nargs="+", type=int, default=[65536], help="Shortlist sizes to emit (default: 65536)")
    ap.add_argument("--out-dir", default="./draft_vocab", help="Output directory for draft_rows_<K>.bin")
    ap.add_argument("--min-coverage", type=float, default=0.993, help="Target held-out token coverage threshold")
    a = ap.parse_args()

    allowed = None
    if a.target_active and os.path.exists(a.target_active):
        with open(a.target_active, "rb") as f:
            magic, ver, nv, nr = struct.unpack("<4sIII", f.read(16))
            assert magic == b"ACT1" and ver == 1 and nv == a.n_vocab, (magic, ver, nv, a.n_vocab)
            allowed = set(struct.unpack(f"<{nr}i", f.read(4 * nr)))

    # Preserve byte/control/ASCII and high-ID special token ranges (e.g. <|im_start|>, <think>).
    must_keep = set(range(min(512, a.n_vocab)))
    must_keep.update(range(max(0, a.n_vocab - 1024), a.n_vocab))
    for ch in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "\n", " ", "\t"):
        must_keep.update(tok_ids_http(ch, a.url, add_special=False))

    freq = collections.Counter()
    for p, w in ((a.tune_jp, 2), (a.tune_code, 2), (a.tune_en, 1)):
        t = load_text(p)
        if t:
            for tid in tok_ids_http(t, a.url):
                if allowed is None or tid in allowed or tid in must_keep:
                    freq[tid] += w

    val_sets = {}
    for name, p in (("cert_jp", a.cert_jp), ("cert_code", a.cert_code), ("cert_en", a.cert_en)):
        t = load_text(p)
        if t:
            val_sets[name] = tok_ids_http(t, a.url)

    # Empirical frequency + smooth BPE merge-order prior (lower ID = higher pretraining frequency).
    candidates = sorted(allowed) if allowed is not None else list(range(a.n_vocab))
    ranked = sorted(
        (tid for tid in candidates if tid not in must_keep),
        key=lambda tid: (freq.get(tid, 0) + 12000.0 / (tid + 400.0)),
        reverse=True,
    )
    os.makedirs(a.out_dir, exist_ok=True)
    for k in a.sizes:
        chosen = set(must_keep)
        for tid in ranked:
            if len(chosen) >= k:
                break
            chosen.add(tid)
        rows = sorted(chosen)
        covs = {name: (sum(1 for t in toks if t in chosen) / len(toks) if toks else 0.0)
                for name, toks in val_sets.items()}
        status = ("PASS" if all(v >= a.min_coverage for v in covs.values()) else "BELOW_TARGET") if covs else "NO_VAL"
        out_path = os.path.join(a.out_dir, f"draft_rows_{k}.bin")
        with open(out_path, "wb") as f:
            f.write(struct.pack("<4sIII", b"ACT1", 1, a.n_vocab, len(rows)))
            f.write(struct.pack(f"<{len(rows)}i", *rows))
        cstr = " ".join(f"{n}={100*v:.2f}%" for n, v in covs.items())
        print(f"wrote {out_path}: rows={len(rows)}/{a.n_vocab} {cstr} {status}")


if __name__ == "__main__":
    main()
