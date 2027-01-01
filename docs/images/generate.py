#!/usr/bin/env python3
"""Regenerate the README figures (light and dark SVGs). Standard library only.

Usage: python3 docs/images/generate.py
Figures are 480 units wide with text of 15 units or more, so they stay readable on phones.
"""

from pathlib import Path

OUT = Path(__file__).parent
W = 480
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", sec="#5c5c5c", line="#8a8a8a", soft="#f0f0f0", blue="#257de0", red="#d9403c", link="#1a62b8"),
    "dark": dict(bg="#191919", ink="#efefef", sec="#a6a6a6", line="#7d7d7d", soft="#2b2b2b", blue="#338ced", red="#e5534f", link="#79b4f5"),
}

# Median tok/s from docs/benchmarks.md, section 2: (label, v29-turbo, v30)
SPEED = [
    ("Prefill", [("10K prompt, cold", 463.6, 608.5), ("10K cached + ~1.2K new", 370.6, 455.9)]),
    ("Decode", [("Japanese, thinking off", 28.73, 29.97), ("Japanese, thinking on", 25.26, 23.90),
                ("Code, greedy", 35.11, 31.81), ("Code, thinking off", 39.26, 34.73), ("Tool call", 39.39, 31.83)]),
]
# Median seconds per turn, same weights on both sides, from docs/benchmarks.md, section 3: (label, before, after)
TURN = [
    ("10K-token context, 200 tokens out", [("Cold prompt", 27.923, 22.792), ("Cached, ~1.2K new", 9.380, 8.281)]),
    ("Short prompt, 256 tokens out", [("Japanese, thinking off", 11.754, 9.305), ("Japanese, thinking on", 13.441, 11.920),
                                      ("Code, thinking off", 9.544, 8.055)]),
]
# Median wall seconds, v0 vs v31, from docs/benchmarks.md, section 4.4: (label, v0, v31[, note shown instead of the change])
V0_V31 = [
    ("5-turn agent session", [("10K prompt + 4 long tool outputs", 99.29, 50.84)]),
    ("Short prompt, 256 tokens out", [("Japanese, thinking off", 13.39, 9.80), ("Japanese, thinking on", 11.62, 11.52, "no clear change"),
                                      ("Code, thinking off", 9.47, 8.18), ("Code, thinking on", 11.47, 8.90)]),
]
# Total seconds for 12 agent tasks, 3 runs each, from docs/benchmarks.md, section 5.1: (label, seconds, highlighted)
GATEWAY = [("No gateway", 1001.92, False), ("v31: NPU scoring", 727.24, False),
           ("v32: NPU scoring", 716.18, False), ("v32: rules only (default)", 674.81, True)]
VOCAB, DRAFT = 248320, 65536


def text(x, y, s, fill, size=15, weight=400, anchor="start"):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{s}</text>'


def rect(x, y, w, h, fill="none", stroke="none", r=4):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'


def arrow(d, c):
    return f'<path d="{d}" fill="none" stroke="{c["ink"]}" stroke-width="2" marker-end="url(#a)"/>'


def svg(height, title, body, c):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" font-family="{FONT}">',
        f"<title>{title}</title>",
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="{c["ink"]}"/></marker></defs>',
        rect(0, 0, W, height, c["bg"], r=8), *body, "</svg>", ""])


def speed(c):
    b = [text(16, 32, "Prefill is faster; most decoding is slower", c["ink"], 18, 700),
         text(16, 55, "Median tok/s, v29-turbo → v30", c["sec"])]
    zero, k, y = 208, 6.0, 90
    top = y - 14
    for group, rows in SPEED:
        b.append(text(16, y, group, c["ink"], 16, 700))
        y += 26
        for name, old, new in rows:
            pct = (new / old - 1) * 100
            w = abs(pct) * k
            x = zero if pct > 0 else zero - w
            b += [text(16, y, name, c["ink"]), text(464, y, f"{old:.1f} → {new:.1f}", c["sec"], anchor="end"),
                  rect(x, y + 8, w, 14, c["blue"] if pct > 0 else c["red"], r=2)]
            label = f'{"+" if pct > 0 else "−"}{abs(pct):.1f}%'
            b.append(text(zero + w + 8 if pct > 0 else zero + 8, y + 20, label, c["ink"], 15, 700))
            b.append(f'<path d="M{zero} {y + 5}v20" stroke="{c["line"]}" stroke-width="1.5"/>')
            y += 50
        y += 8
    return svg(y - 24, "Change in median throughput, v29-turbo to v30", b, c)


def before_after(c, heading, old_name, new_name, groups, k, title):
    b = [text(16, 32, heading, c["ink"], 18, 700),
         rect(16, 45, 12, 12, c["line"], r=2), text(34, 56, old_name, c["sec"]),
         rect(100, 45, 12, 12, c["blue"], r=2), text(118, 56, new_name, c["sec"]),
         text(464, 56, "seconds, lower is better", c["sec"], anchor="end")]
    y = 92
    for group, rows in groups:
        b.append(text(16, y, group, c["ink"], 16, 700))
        y += 26
        for name, old, new, *note in rows:
            change = note[0] if note else f"−{(1 - new / old) * 100:.0f}%"
            b += [text(16, y, name, c["ink"]), text(464, y, change, c["ink"], 16, 700, "end"),
                  rect(16, y + 8, old * k, 14, c["line"], r=2), text(16 + old * k + 8, y + 20, f"{old:.1f}", c["sec"]),
                  rect(16, y + 24, new * k, 14, c["blue"], r=2), text(16 + new * k + 8, y + 37, f"{new:.1f}", c["ink"], 15, 700)]
            y += 62
        y += 8
    return svg(y - 16, title, b, c)


def turn(c):
    return before_after(c, "Turns finish sooner on the same model", "Before", "After", TURN, 13.6,
                        "Time per turn before and after the optimizations, same model weights")


def v0_v31(c):
    return before_after(c, "From v0 to v31, everything on", "v0", "v31 (with NPU)", V0_V31, 3.9,
                        "Time per task, v0 compared with v31 with every option and the NPU on")


def gateway(c):
    b = [text(16, 32, "Agent tasks finish sooner with rules alone", c["ink"], 18, 700),
         text(16, 55, "Total seconds, 12 tasks × 3 runs, lower is better", c["sec"])]
    y = 90
    for name, seconds, highlighted in GATEWAY:
        w = seconds * 0.38
        b += [text(16, y, name, c["ink"], 15, 700 if highlighted else 400),
              rect(16, y + 8, w, 14, c["blue"] if highlighted else c["line"], r=2),
              text(16 + w + 8, y + 20, f"{seconds:,.0f}", c["ink"], 15, 700 if highlighted else 400)]
        y += 48
    return svg(y - 12, "Total time for 12 synthetic agent tasks with and without the gateway", b, c)


def pipeline(c):
    b = [text(120, 32, "CPU", c["ink"], 18, 700, "middle"), text(360, 32, "GPU (Radeon 890M)", c["ink"], 18, 700, "middle")]
    for x, y, name, sub, patch in [
        (16, 48, "Embedding lookup", "per-layer table", "0003"),
        (256, 48, "40 model layers", "DeltaNet, attention, MoE", "0001, 0002"),
        (256, 208, "LM head", "scores the vocabulary", "0002"),
        (16, 208, "Sampler", "picks the token", "0004 (optional)"),
    ]:
        b += [rect(x, y, 208, 94, c["bg"], c["line"]), text(x + 14, y + 28, name, c["ink"], 17, 700),
              text(x + 14, y + 51, sub, c["sec"]), text(x + 14, y + 77, patch, c["link"], 15, 700)]
    b += [arrow("M224 95H254", c), arrow("M360 142V206", c), arrow("M256 255H226", c), arrow("M60 208V144", c),
          text(74, 164, "repeat, drafting", c["ink"]), text(74, 183, "ahead", c["ink"]), text(124, 183, "0005", c["link"], 15, 700),
          rect(16, 326, 448, 44, c["soft"]), text(240, 354, "64 GiB DDR5, shared by CPU and GPU", c["ink"], 16, 700, "middle")]
    for x in (120, 360):
        b.append(f'<path d="M{x} 302V326" stroke="{c["line"]}" stroke-width="1.5"/>')
    return svg(386, "One generation step across the CPU and GPU, with the patch that changes each stage", b, c)


def draftshort(c):
    full = 448
    d = full * DRAFT / VOCAB
    b = [text(16, 32, "1. Draft", c["ink"], 18, 700), text(16, 55, "The small MTP head guesses up to 2 tokens", c["sec"]),
         rect(16, 68, full, 30, c["soft"], c["line"], 2), rect(16, 68, d, 30, c["blue"], r=2),
         text(16, 120, f"{DRAFT:,} rows scored", c["ink"], 15, 700), text(464, 120, "the rest are skipped", c["sec"], anchor="end"),
         arrow("M240 134V160", c),
         text(16, 184, "2. Verify", c["ink"], 18, 700), text(16, 207, "The full model checks every guess", c["sec"]),
         rect(16, 220, full, 30, c["blue"], r=2), text(16, 272, f"All {VOCAB:,} rows scored", c["ink"], 15, 700)]
    for x, name, sub in [(16, "Accepted", "keep the guess"), (248, "Rejected", "use the full model’s token")]:
        b += [arrow(f"M{x + 108} 284V304", c), rect(x, 306, 216, 60, c["bg"], c["line"]),
              text(x + 14, 331, name, c["ink"], 16, 700), text(x + 14, 353, sub, c["sec"])]
    return svg(382, "DraftShort: draft from 65,536 rows, verify against all 248,320 rows", b, c)


if __name__ == "__main__":
    for theme, colors in THEMES.items():
        for fig in (turn, v0_v31, gateway, speed, pipeline, draftshort):
            (OUT / f"{fig.__name__.replace("_", "-")}-{theme}.svg").write_text(fig(colors), encoding="utf-8")
