#!/usr/bin/env python3
"""Build disjoint >=80,000-token tune/cert evaluation corpora (JP, EN, Code) from user-supplied public directories.

Uses Python stdlib only; counts exact tokens via llama-tokenize or a running llama-server /tokenize endpoint.
Enforces zero overlap via document-level SHA256 bucketing plus 64-character shingle cross-checking.

Recommended public corpus sources (download directly under their respective licenses):
  - JP   (--jp-dirs):   Japanese Wikipedia dump extract / Aozora Bunko (public domain) / CC-100 (ja)
  - EN   (--en-dirs):   WikiText-2 / llama.cpp docs/
  - Code (--code-dirs): llama.cpp src/, ggml/src/, common/, tools/server/
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.request

MIN_TOKENS = 80000
SHINGLE_N = 64
JP_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def tokenize_count_http(text, url):
    req = urllib.request.Request(
        url.rstrip("/") + "/tokenize",
        json.dumps({"content": text, "add_special": False}).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.loads(r.read())["tokens"])


def tokenize_count_bin(path, model_path, tok_bin):
    cmd = [tok_bin, "-m", model_path, "-f", str(path), "--ids", "--no-bos"]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=300)
    return len([x for x in re.split(r"[\s,]+", out.strip().strip("[]")) if x])


def count_tokens(path, text, args):
    if not text:
        return 0
    if args.tok_bin and args.model:
        return tokenize_count_bin(path, args.model, args.tok_bin)
    total = 0
    for i in range(0, len(text), 200_000):
        total += tokenize_count_http(text[i:i + 200_000], args.url)
    return total


def jp_ratio(text):
    if not text:
        return 0.0
    return len(JP_RE.findall(text)) / max(1, len(text))


def load_docs_from_dirs(dirs, exts, min_bytes=400, max_file_bytes=250_000, min_jp=0.0, max_jp=1.0, exclude_hashes=None):
    docs, seen_hashes = [], set(exclude_hashes or ())
    for d in dirs:
        root = pathlib.Path(d)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if p.name.lower() in ("cmakelists.txt", "requirements.txt", "requirements-all.txt") or p.name.lower().startswith("requirements"):
                continue
            if any(part.startswith(".") or part in ("node_modules", "build", "ccache", "__pycache__") for part in p.parts):
                continue
            try:
                sz = p.stat().st_size
                if sz < min_bytes or sz > max_file_bytes:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                continue
            if len(txt) < min_bytes:
                continue
            rjp = jp_ratio(txt)
            if rjp < min_jp or rjp > max_jp:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            docs.append((h, str(p), txt))
    return docs


def shingles(text):
    norm = re.sub(r"\s+", " ", text)
    if len(norm) < SHINGLE_N:
        return set()
    return {norm[i:i + SHINGLE_N] for i in range(0, len(norm) - SHINGLE_N + 1, 32)}


def split_disjoint(docs, target_chars):
    tune, cert = [], []
    tune_c = cert_c = 0
    docs_sorted = sorted(docs, key=lambda x: x[0])
    tune_sh, cert_sh = set(), set()
    for h, src, txt in docs_sorted:
        bucket = int(h[:2], 16) % 2
        if bucket == 0 and tune_c < target_chars:
            sh = shingles(txt)
            if sh and (sh & cert_sh):
                continue
            tune.append((src, txt))
            tune_c += len(txt)
            tune_sh.update(sh)
        elif cert_c < target_chars:
            sh = shingles(txt)
            if sh and (sh & tune_sh):
                continue
            cert.append((src, txt))
            cert_c += len(txt)
            cert_sh.update(sh)
        if tune_c >= target_chars and cert_c >= target_chars:
            break
    return tune, cert


def write_and_verify(out_dir, lang, tune, cert, args):
    sep = "\n\n"
    res = {}
    for split, items in (("tune", tune), ("cert", cert)):
        out_path = pathlib.Path(out_dir) / f"{split}_{lang}.txt"
        body = sep.join(txt for _, txt in items)
        out_path.write_text(body, encoding="utf-8")
        ntok = count_tokens(out_path, body, args)
        ok = ntok >= args.min_tokens
        res[split] = {
            "path": str(out_path), "docs": len(items),
            "bytes": len(body.encode("utf-8")), "tokens": ntok,
            "ok": ok, "sample_sources": [os.path.basename(s) for s, _ in items[:5]],
        }
        print(f"  [{split:4s}_{lang:4s}] docs={len(items):4d} bytes={res[split]['bytes']:8d} tokens={ntok:7d} {'OK' if ok else 'SHORT!'}", flush=True)
    sh_t = {sh for _, txt in tune for sh in list(shingles(txt))[::2]}
    sh_c = {sh for _, txt in cert for sh in list(shingles(txt))[::2]}
    ov = len(sh_t & sh_c)
    res["overlap_shingles"] = ov
    print(f"  [overlap {lang}] shared 64-char shingles = {ov}", flush=True)
    assert ov == 0, f"OVERLAP DETECTED in {lang}: {ov} shared 64-char shingles between tune and cert!"
    return res


def main():
    ap = argparse.ArgumentParser(description="Build disjoint >=80K-token tune/cert corpora from public text directories.")
    ap.add_argument("--out-dir", default="./corpora")
    ap.add_argument("--code-dirs", nargs="+", default=[], help="Public source code directories (e.g. llama.cpp src/ ggml/src/ common/)")
    ap.add_argument("--en-dirs", nargs="+", default=[], help="Public English text directories (e.g. WikiText-2 / llama.cpp docs/)")
    ap.add_argument("--jp-dirs", nargs="+", default=[], help="Public Japanese text directories (e.g. JA Wikipedia / Aozora Bunko)")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--tok-bin", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--min-tokens", type=int, default=MIN_TOKENS)
    ap.add_argument("--manifest", default="")
    a = ap.parse_args()

    if not (a.code_dirs or a.en_dirs or a.jp_dirs):
        ap.error("Provide at least one of --code-dirs, --en-dirs, or --jp-dirs.")

    os.makedirs(a.out_dir, exist_ok=True)
    manifest = {"min_tokens": a.min_tokens, "corpora": {}}
    seen_hashes = set()

    if a.code_dirs:
        code_docs = load_docs_from_dirs(a.code_dirs, {".cpp", ".h", ".c", ".py", ".comp", ".glsl", ".go", ".rs"}, max_jp=0.05)
        seen_hashes.update(h for h, _, _ in code_docs)
        if code_docs:
            manifest["corpora"]["code"] = write_and_verify(a.out_dir, "code", *split_disjoint(code_docs, 420_000), a)
        else:
            print("WARN: --code-dirs matched 0 eligible files; skipping code.", file=sys.stderr)

    if a.en_dirs:
        en_docs = load_docs_from_dirs(a.en_dirs, {".md", ".txt", ".rst"}, max_jp=0.01, exclude_hashes=seen_hashes)
        seen_hashes.update(h for h, _, _ in en_docs)
        if en_docs:
            manifest["corpora"]["en"] = write_and_verify(a.out_dir, "en", *split_disjoint(en_docs, 520_000), a)
        else:
            print("WARN: --en-dirs matched 0 eligible files; skipping en.", file=sys.stderr)

    if a.jp_dirs:
        jp_docs = load_docs_from_dirs(a.jp_dirs, {".txt", ".md"}, min_jp=0.30, exclude_hashes=seen_hashes)
        if jp_docs:
            manifest["corpora"]["jp"] = write_and_verify(a.out_dir, "jp", *split_disjoint(jp_docs, 280_000), a)
        else:
            print("WARN: --jp-dirs matched 0 eligible files; skipping jp.", file=sys.stderr)

    mpath = a.manifest or os.path.join(a.out_dir, "manifest.json")
    pathlib.Path(mpath).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    all_ok = bool(manifest["corpora"]) and all(v[s]["ok"] for v in manifest["corpora"].values() for s in ("tune", "cert"))
    print(f"Manifest saved: {mpath} | domains={list(manifest['corpora'].keys())} | all_ok={all_ok}")
    sys.exit(0 if all_ok else 2)


if __name__ == "__main__":
    main()
