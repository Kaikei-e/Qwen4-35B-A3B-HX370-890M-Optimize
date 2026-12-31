#!/usr/bin/env python3
"""Generate compact JPG1 binary rule table (and optional ACT1 active-rows table) for llama.cpp jp-guard.

Pure Python standard library (zero third-party dependencies). Reads the GGUF vocabulary
directly from a local Qwen4-35B-A3B GGUF file and classifies tokens into mutually exclusive
tiers to mitigate cross-lingual code-switching during single-user Japanese inference:
  - T1/T2/T3: Non-Japanese CJK / simplified-only glyphs & audited JIS L2 radicals
  - T4: Unambiguous shared-kanji non-Japanese compounds + 2-token bigrams
  - T5: Non-Japanese foreign scripts (Cyrillic, Arabic, Hangul, Thai, Devanagari, Hebrew, etc.)
  - EN prose class (optional via --en-freq): common English prose words minus tech/CS allowlist

NOTICE ON OPTIONAL --en-freq WORD LISTS (NOT BUNDLED):
  - `google-10000-english` derives from the Google Web 1T 5-gram corpus (LDC); verify
    LDC licensing restrictions before commercial use.
  - `wordfreq` distributes code under Apache-2.0 and frequency data under CC-BY-SA-4.0.
  This script works without --en-freq (emitting CJK/foreign rules only).
"""

import argparse
import os
import struct
import sys

# Explicitly whitelisted Japanese characters (2010 Joyo additions outside CP932, Jinmeiyo,
# common Japanese name/kyujitai kanji, and loanword/medical kanji).
EXTRA_SAFE_JP = set(
    "𠮷剝塡頰𠮟﨑髙晚"
    "俱俠吞噓嚙囊姸屛屢幷搔瘦禱竈繡繫萊蔣蟬蠟軀醬醱顚鷗麴麵彅塚"
    "珈琲瘀焰"
)
for _cp in range(0xFA30, 0xFA6E):
    EXTRA_SAFE_JP.add(chr(_cp))

# Audited JIS X 0208 Level 2 simplified-only / radical glyphs (無/豊 remain untouched).
T3_EXPANDED = set("冲决并从儿范个广厂无")

# Unambiguous shared-kanji Chinese-only single tokens (exact trimmed match).
T4_SINGLE = {
    "背后", "当天", "手机", "屏蔽", "亮度", "知道", "能不能", "很多", "很快", "很好",
    "不太", "有点", "也是", "夏天", "冬天", "然后", "最后", "之后", "以后", "后来",
    "后面", "后果", "耳机", "立刻", "自行", "不然", "不然則", "推广", "金流", "春晩",
}

# Unambiguous 2-token Chinese bigrams (zero Japanese compound overlaps).
CN_BIGRAMS = [
    ("耳", "机", -10.0), ("推", "广", -12.0), ("立", "刻", -10.0), ("不", "然", -10.0),
    ("当", "天", -10.0), ("手", "机", -10.0), ("背", "后", -10.0), ("屏", "蔽", -10.0),
    ("亮", "度", -10.0), ("知", "道", -10.0), ("很", "多", -10.0), ("很", "快", -10.0),
    ("很", "好", -10.0), ("有", "点", -10.0), ("夏", "天", -10.0), ("冬", "天", -10.0),
    ("春", "晩", -10.0),
]

STRIP_CHARS = " \t\r\n、。，：；（）()「」『』\"'"

# Critical Japanese characters & words that must never be penalized.
MUST_PRESERVE_CHARS = "髙﨑𠮷𠮟剝塡頰彅塚鷗桜晚珈琲沖決並従児範個"
MUST_PRESERVE_WORDS = [
    "背後", "決定", "範囲", "季節", "伝統", "類型", "疲労", "問題", "理解",
    "実際", "開発", "準備", "不要", "明白", "非常", "皇后", "衝動", "購買",
    "独自行動", "資金流入", "自転車",
    "α", "β", "γ", "Δ", "Σ", "Ω", "π", "μm", "θ", "café", "naïve", "résumé", "Pokémon",
]

# General technical / CS / SI allowlist subtracted from optional --en-freq prose lists.
_TRIM_GENERIC = {
    "list", "mode", "name", "page", "post", "read", "write", "state", "table", "task", "test", "try",
    "type", "user", "window", "line", "make", "copy", "clone", "sleep", "memory", "path", "port", "pull",
    "push", "put", "sort", "tag", "value",
}
TECH_ALLOW = {
    "api", "app", "apps", "array", "async", "atomic", "aws", "bash", "bit", "bits", "bool", "boolean",
    "branch", "buffer", "build", "byte", "bytes", "cache", "call", "callback", "char", "class", "cli",
    "client", "cloud", "cluster", "code", "commit", "compiler", "config", "const", "container",
    "context", "core", "cpu", "cron", "css", "csv", "cuda", "data", "database", "db", "debug", "default",
    "defer", "delete", "deploy", "dev", "diff", "disk", "dns", "docker", "dom", "driver", "echo", "enum",
    "env", "err", "error", "errors", "eval", "event", "exec", "export", "false", "file", "files", "float",
    "fork", "framework", "func", "function", "gc", "get", "git", "github", "go", "golang", "gpu", "grep",
    "grpc", "hash", "heap", "host", "html", "http", "https", "id", "import", "index", "info", "init", "int",
    "interface", "io", "ios", "ip", "ipv4", "ipv6", "json", "kernel", "key", "keys", "kubernetes",
    "latency", "lib", "linux", "load", "local", "lock", "log", "logs", "loop", "lru", "mac", "macos",
    "main", "map", "maps", "markdown", "max", "merge", "method", "min", "mock",
    "model", "module", "mutex", "net", "network", "nil", "node", "null", "obj", "object", "oom",
    "os", "output", "package", "param", "parse", "patch", "pdf", "pid", "pipe", "plugin",
    "pod", "pr", "print", "proc", "process", "prod", "prompt", "proto", "proxy",
    "python", "query", "queue", "race", "ram", "range", "redis", "ref", "regex",
    "repo", "request", "reset", "response", "rest", "return", "root", "route", "rpc", "rss", "rust", "sdk",
    "select", "server", "set", "shell", "slice", "socket", "sql", "ssh", "ssl", "stack",
    "static", "std", "stdout", "stderr", "stdin", "stream", "string", "struct", "sudo", "swap", "switch",
    "sync", "sys", "systemd", "tcp", "thread", "timeout", "tls", "token",
    "tokens", "toml", "tool", "tools", "trace", "true", "ttl", "types", "udp", "ui", "uid",
    "unix", "url", "urls", "utf", "ux", "val", "var", "vec", "version", "vm", "void", "vram",
    "vulkan", "web", "webhook", "websocket", "wifi", "windows", "xml", "yaml", "yml",
    "zip", "zoom", "slack", "google", "apple", "amazon", "microsoft", "meta", "nvidia", "amd",
    "intel", "ubuntu", "debian", "postgres", "postgresql", "mysql", "sqlite", "nginx",
    "gtt", "ddr", "nvme", "pcie", "hdmi", "usb", "led", "lcd", "oled", "npu", "tpu", "llm",
    "ai", "ml", "rag", "moe", "kv", "fp", "bf", "uint", "si", "nm", "um", "mm", "cm", "km", "ms", "ns",
    "hz", "khz", "mhz", "ghz", "kb", "mb", "gb", "tb", "kib", "mib", "gib", "ph", "uv", "co",
    "cafe", "naive", "resume", "pokemon", "vs", "etc", "ok", "ng", "no", "yes", "on", "off", "ad", "ads",
    "pc", "tv", "ec", "sns", "dm", "faq", "todo", "memo", "copyright", "license", "mit", "apache", "bsd",
} - _TRIM_GENERIC

EN_CONTRACTIONS = {
    "aren't", "can't", "couldn't", "didn't", "doesn't", "don't", "hadn't", "hasn't", "haven't",
    "isn't", "it's", "let's", "mustn't", "shouldn't", "that's", "there's", "they're", "wasn't",
    "we're", "weren't", "won't", "wouldn't", "you're", "i'm", "i've", "i'll",
}


def read_gguf_vocab(path: str):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_bytes():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)

        scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(t: int):
            if t == 8:
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(cnt):
                        n = struct.unpack("<Q", f.read(8))[0]
                        f.seek(n, 1)
                else:
                    f.seek(cnt * scalar_sizes[et], 1)
            else:
                f.seek(scalar_sizes[t], 1)

        tokens = None
        ttypes = None
        special_meta = {}
        for _ in range(n_kv):
            k = read_bytes().decode("utf-8")
            t = struct.unpack("<I", f.read(4))[0]
            if k == "tokenizer.ggml.tokens":
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8, f"Unexpected token array type: {et}"
                tokens = [read_bytes().decode("utf-8", errors="replace") for _ in range(cnt)]
            elif k == "tokenizer.ggml.token_type":
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et in (4, 5), f"Unexpected token_type array type: {et}"
                fmt = "<" + ("I" if et == 4 else "i") * cnt
                ttypes = list(struct.unpack(fmt, f.read(4 * cnt)))
            elif k.startswith("tokenizer.ggml.") and k.endswith("_token_id"):
                special_meta[k] = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(t)

        if tokens is None:
            raise RuntimeError("tokenizer.ggml.tokens not found in GGUF")
        if ttypes is None:
            ttypes = [1] * len(tokens)
        return tokens, ttypes, special_meta


def build_gpt2_u2b():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


U2B = build_gpt2_u2b()


def decode_qwen_tok(s: str):
    try:
        return bytes(U2B[ch] for ch in s).decode("utf-8", errors="strict")
    except (KeyError, UnicodeDecodeError):
        return None


def enc_ok(ch: str, enc: str) -> bool:
    try:
        ch.encode(enc)
        return True
    except UnicodeEncodeError:
        return False


def is_safe_jp_char(ch: str) -> bool:
    return ch in EXTRA_SAFE_JP or enc_ok(ch, "shift_jis_2004") or enc_ok(ch, "cp932")


def is_cjk(cp: int) -> bool:
    return (
        (0x3400 <= cp <= 0x4DBF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x2EE5F)
    )


def has_jp_kana(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (
            (0x3040 <= cp <= 0x309F)
            or (0x30A0 <= cp <= 0x30FF)
            or (0x31F0 <= cp <= 0x31FF)
            or (0xFF65 <= cp <= 0xFF9F)
            or ch in "々〆〇ヶヵ"
        ):
            return True
    return False


def is_foreign_non_greek(cp: int) -> bool:
    return (
        (0x0400 <= cp <= 0x052F)  # Cyrillic
        or (0x0600 <= cp <= 0x06FF)  # Arabic
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
        or (0xAC00 <= cp <= 0xD7AF)  # Hangul
        or (0x1100 <= cp <= 0x11FF)
        or (0x3130 <= cp <= 0x318F)
        or (0x0E00 <= cp <= 0x0E7F)  # Thai
        or (0x0900 <= cp <= 0x097F)  # Devanagari
        or (0x0590 <= cp <= 0x05FF)  # Hebrew
        or (0x1EA0 <= cp <= 0x1EF9)  # Vietnamese-exclusive Latin
        or cp in (
            0x0110, 0x0111, 0x01A0, 0x01A1, 0x01AF, 0x01B0,
            0x0102, 0x0103, 0x0128, 0x0129, 0x0168, 0x0169,
        )
    )


def is_greek(cp: int) -> bool:
    return (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF)


def build_en_sets(freq_path, top_func=400, top_cont=10000):
    if not freq_path or not os.path.exists(freq_path):
        print("INFO: --en-freq not provided; emitting CJK/foreign rules without EN prose class", file=sys.stderr)
        return set(), set()
    words = []
    with open(freq_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            w = parts[0].lower()
            if w.isalpha() and len(w) >= 3 and w not in TECH_ALLOW:
                words.append(w)
    func = set(words[:top_func]) | EN_CONTRACTIONS
    cont = set(words[top_func:top_cont]) - func
    return func, cont


def main():
    ap = argparse.ArgumentParser(description="Build JPG1 jp-guard rules and optional ACT1 ActiveRows table from a local GGUF.")
    ap.add_argument("--model", required=True, help="Path to local Qwen4-35B-A3B GGUF file (shard 1 if split)")
    ap.add_argument("--en-freq", default="", help="Optional path to plain-text English word frequency list (not bundled)")
    ap.add_argument("--out", default="./jp_guard_v1.bin", help="Output JPG1 rules binary path")
    ap.add_argument("--active-rows-out", default="", help="Optional output ACT1 ActiveRows binary path (e.g. ./active_rows_v1.bin)")
    ap.add_argument("--t1-bias", type=float, default=-12.0)
    ap.add_argument("--t2-bias", type=float, default=-8.0)
    ap.add_argument("--t3-bias", type=float, default=-10.0)
    ap.add_argument("--t4-bias", type=float, default=-10.0)
    ap.add_argument("--t5-bias", type=float, default=-12.0)
    ap.add_argument("--en-func-bias", type=float, default=-10.0)
    ap.add_argument("--en-cont-bias", type=float, default=-8.0)
    args = ap.parse_args()

    for ch in MUST_PRESERVE_CHARS:
        if not is_safe_jp_char(ch):
            raise AssertionError(f"Critical JP char {ch} (U+{ord(ch):04X}) failed is_safe_jp_char")

    tokens, ttypes, special_meta = read_gguf_vocab(args.model)
    special_ids = set(special_meta.values())
    en_func, en_cont = build_en_sets(args.en_freq)

    token_rules, cp_bans_map, dec_to_ids = [], {}, {}
    for tid, (raw_s, tt) in enumerate(zip(tokens, ttypes)):
        if tt != 1 or tid in special_ids:
            continue
        if (raw_s.startswith("<|") and raw_s.endswith("|>")) or raw_s in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
            continue
        dec = decode_qwen_tok(raw_s)
        if dec is None:
            continue
        dec_to_ids.setdefault(dec, []).append(tid)
        if has_jp_kana(dec):
            continue

        cjk = [c for c in dec if is_cjk(ord(c))]
        if any(not is_safe_jp_char(c) for c in cjk):
            token_rules.append((tid, 1, 0, 0, args.t1_bias))
            for c in cjk:
                if not is_safe_jp_char(c):
                    cp_bans_map[ord(c)] = min(cp_bans_map.get(ord(c), 0.0), args.t1_bias)
        elif any(enc_ok(c, "shift_jis_2004") and not enc_ok(c, "cp932") and c not in EXTRA_SAFE_JP for c in cjk):
            token_rules.append((tid, 2, 0, 0, args.t2_bias))
            for c in cjk:
                if enc_ok(c, "shift_jis_2004") and not enc_ok(c, "cp932") and c not in EXTRA_SAFE_JP:
                    cp_bans_map[ord(c)] = min(cp_bans_map.get(ord(c), 0.0), args.t2_bias)
        elif any(c in T3_EXPANDED for c in cjk):
            token_rules.append((tid, 3, 0, 0, args.t3_bias))
            for c in cjk:
                if c in T3_EXPANDED:
                    cp_bans_map[ord(c)] = min(cp_bans_map.get(ord(c), 0.0), args.t3_bias)
        elif dec.strip(STRIP_CHARS) in T4_SINGLE:
            token_rules.append((tid, 4, 0, 0, args.t4_bias))
        elif any(is_foreign_non_greek(ord(c)) for c in dec) or sum(1 for c in dec if is_greek(ord(c))) >= 2:
            token_rules.append((tid, 5, 0, 0, args.t5_bias))
            for c in dec:
                if is_foreign_non_greek(ord(c)):
                    cp_bans_map[ord(c)] = min(cp_bans_map.get(ord(c), 0.0), args.t5_bias)
        elif dec.isascii():
            # Punctuation-prefixed prose splices (e.g. ".kill", "_MANY") get flg=0 so
            # jp-guard's in_ascii_word state still protects real identifiers (os.path, e-Tax).
            punct_pref = len(dec) >= 4 and dec[0] in ".:_-"
            w = dec[1:] if punct_pref else dec.lstrip(" ")
            w_no_apos = w.replace("'", "")
            if w_no_apos.isalpha() and len(w_no_apos) >= 3 and (punct_pref or not (w.isupper() and len(w) <= 5)):
                wl = w.lower()
                flg = 0 if punct_pref else (1 if dec.startswith(" ") else 0)
                if wl in en_func:
                    token_rules.append((tid, 6, flg, 0, args.en_func_bias))
                elif wl in en_cont:
                    token_rules.append((tid, 7, flg, 0, args.en_cont_bias))

    bigrams = []
    for p, c, b in CN_BIGRAMS:
        for tid in dec_to_ids.get(c, []):
            bigrams.append((ord(p), tid, b))
    token_rules.sort()
    bigrams.sort()
    cp_bans = sorted(cp_bans_map.items())

    rule_ids = {r[0] for r in token_rules}
    for w in MUST_PRESERVE_WORDS:
        for tid in dec_to_ids.get(w, []):
            assert tid not in rule_ids, f"FALSE POSITIVE on preserved word {w!r} (id={tid})"
    for ch in MUST_PRESERVE_CHARS:
        for tid in dec_to_ids.get(ch, []):
            assert tid not in rule_ids, f"FALSE POSITIVE on preserved char {ch!r} (id={tid})"

    anchor_toks = []  # Tokenized via BPE common_tokenize() in C++ at runtime

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<4sIIIIII", b"JPG1", 1, len(tokens), len(token_rules), len(cp_bans), len(bigrams), len(anchor_toks)))
        for tid, cls, flg, rsv, b in token_rules:
            f.write(struct.pack("<iBBhf", tid, cls, flg, rsv, b))
        for cp, b in cp_bans:
            f.write(struct.pack("<If", cp, b))
        for pcp, tid, b in bigrams:
            f.write(struct.pack("<Iif", pcp, tid, b))
        for tid in anchor_toks:
            f.write(struct.pack("<i", tid))
    print(f"Wrote {args.out}: rules={len(token_rules)} cp_bans={len(cp_bans)} bigrams={len(bigrams)}")

    if args.active_rows_out:
        cold_ids = {tid for tid, cls, _, _, _ in token_rules if cls in (1, 2, 3, 5)}
        active_rows = [tid for tid in range(len(tokens)) if tid not in cold_ids]
        assert active_rows == sorted(active_rows) and len(active_rows) + len(cold_ids) == len(tokens)
        os.makedirs(os.path.dirname(os.path.abspath(args.active_rows_out)), exist_ok=True)
        with open(args.active_rows_out, "wb") as f:
            f.write(struct.pack("<4sIII", b"ACT1", 1, len(tokens), len(active_rows)))
            for tid in active_rows:
                f.write(struct.pack("<i", tid))
        print(f"Wrote {args.active_rows_out}: active={len(active_rows)}/{len(tokens)} ({100*len(active_rows)/len(tokens):.2f}%), skipped={len(cold_ids)}")


if __name__ == "__main__":
    main()
