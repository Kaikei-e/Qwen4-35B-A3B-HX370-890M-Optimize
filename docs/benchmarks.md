# Benchmark Results & Reproduction

[← Back to README](../README.md) · Hardware and software used: [test environment](patches.md#hardware--software-baseline)

## 1. 80K-Token Paired Perplexity / KLD Certification (95% CI Upper Bound Gate)
Measured with identical `llama-perplexity` parameters (`160 chunks × 512 = 81,920` tokens/corpus, `245,760` total tokens, `-c 512 -b 512 -ub 512`, `n_seq=1`) against official `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (`orig` F32). Gate requires **95% CI upper bound** `<= +2.0%` (JP) and `<= +1.5%` (EN, Code).

> **Corpus Provenance Note:** These reference certification scores were measured on disjoint local non-redistributed corpora (`0` shared 64-char shingles between tuning and certification splits). See [Reproducing Benchmarks with Public Corpora](#reproducing-benchmarks-with-public-corpora) to run the exact same gate on public datasets.

| Candidate (vs `orig` F32) | JP (`lim <= +2.0%`) | EN (`lim <= +1.5%`) | Code (`lim <= +1.5%`) | Gate |
|---|---|---|---|---|
| **`ja-clean-Q4_K_M` + `--act-type bf16`** *(Adopted v30)* | **`-6.31% [-6.85%, -5.77%]`** (`KLD 0.2072`, `SameTop 84.39%`) | **`+0.65% [+0.19%, +1.12%]`** (`KLD 0.0751`, `SameTop 89.75%`) | **`+0.51% [+0.12%, +0.90%]`** (`KLD 0.0533`, `SameTop 94.01%`) | **PASS (3/3)** |
| `v29-turbo` + `--act-type bf16` *(Rejected)* | `+1.20% [+0.71%, +1.70%]` (`KLD 0.0840`) | **`+1.29% [+0.87%, +1.72%]` FAIL_CI_HI** (`KLD 0.0585`) | `+0.87% [+0.52%, +1.22%]` (`KLD 0.0416`) | **FAIL (2/3)** |
| `v29-turbo` F32 *(BF16 isolation control)* | — | **`+1.29% [+0.87%, +1.71%]` FAIL_CI_HI** (`KLD 0.0583`, `SameTop 90.46%`) | — | **FAIL (EN)** |

Key finding: Comparing `v29-turbo` BF16 vs F32 on 81,920 EN tokens proves `--act-type bf16` introduces `ΔdPPL = +0.006%` (`ΔKLD = +0.00017`, `130×` below cross-backend Vulkan-vs-CPU noise `0.0221`).

## 2. Final Head-to-Head ABBA (`n=5`, `PERF_LOGGER` OFF)
True interleaved ABBA (`A B B A A B B A A B`, `n=5` runs/condition) comparing legacy **`v29-turbo`** (`b13836-turbo` + double-quantized `Q4_K` head/down_exps, `-ub 1024`, `-t 4`) vs certified **`v30`** (`v30-final` + `ja-clean-Q4_K_M` + `--act-type bf16` + `ActiveRows 177k` + `DraftShort 65k` + `-ub 4096 -tb 12` + `MAX_NODES=30`). Overlapping `[min, max]` ranges are labeled **`no diff`**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
    <img src="images/speed-light.svg" width="520" alt="Change in median throughput from v29-turbo to v30. Prefill: 10K cold +31.3%, 10K cached +23.0%. Decode: Japanese thinking off +4.3%, Japanese thinking on -5.4%, code greedy -9.4%, code thinking off -11.5%, tool call -19.2%.">
  </picture>
</p>

| Case | `v29-turbo` Median `[min, max]` | `v30` (`ja-clean` + BF16) Median `[min, max]` | Verdict |
|---|---|---|---|
| **`agent_10k_cold` Prefill (`10,196` tok)** | `463.6 [458.5, 466.3] tok/s` | **`608.5 [603.1, 609.1] tok/s`** | **`+31.26%`** |
| **`agent_10k_cold` 1-Turn Latency (`TTFT + 200 tok`)** | `28.38 [27.34, 28.92] s` | **`23.46 [23.14, 23.56] s`** | **`-17.35%`** |
| **`agent_10k_cached_1k` Prefill (`10,192` cache + `~1.2K`)** | `370.6 [355.7, 375.1] tok/s` | **`455.9 [441.5, 461.3] tok/s`** | **`+23.02%`** |
| `agent_10k_cached_1k` 1-Turn Latency | `9.42 [9.19, 9.89] s` | `8.69 [8.49, 9.28] s` | `no diff` (`-7.8%` med) |
| **`jp_thinkoff` Decode** | `28.73 [28.10, 29.03] tok/s` (`11.83 c/s`, `acc 1.11`) | **`29.97 [29.27, 30.00] tok/s` (`12.81 c/s`, `acc 1.14`)** | **`+4.32%` tok/s (`+8.28%` cyc/s, `-3.46%` lat)** |
| `jp_greedy` Decode (`think` ON) | `25.26 [24.84, 25.49] tok/s` (`10.50 c/s`, `acc 0.96`) | `23.90 [23.82, 24.53] tok/s` (`10.03 c/s`, `acc 0.86`) | `-5.38%` tok/s (`lat no diff`) |
| `code_greedy` Decode | `35.11 [33.89, 35.35] tok/s` (`13.36 c/s`, `acc 1.47`) | `31.81 [31.02, 31.96] tok/s` (`12.72 c/s`, `acc 1.29`) | `-9.40%` tok/s (`-4.73%` cyc/s) |
| `code_thinkoff` Decode | `39.26 [38.63, 40.22] tok/s` (`14.32 c/s`, `acc 1.71`) | `34.73 [34.24, 34.98] tok/s` (`13.62 c/s`, `acc 1.46`) | `-11.54%` tok/s (`-4.88%` cyc/s) |
| `tool_call` Decode (`gen_n`: `46` vs `85` tok) | `39.39 [38.20, 39.95] tok/s` (`14.88 c/s`, `acc 1.71`) | `31.83 [31.12, 32.16] tok/s` (`12.88 c/s`, `acc 1.32`) | `-19.19%` tok/s (`-13.43%` cyc/s; `pp +9.6%`) |

> **Honest Trade-Off Note:** On `ja-clean-Q4_K_M`, our Commit 2b (`Q8_0 ActiveRows`) + `DraftShort 65k` boosted raw decode speed by **`+19.1% to +20.6%`** over the same engine and model with both features off (`23.17 → 27.60` JP / `28.39 → 34.24` Code before BF16/`nodes=30`). The remaining `-9.4%` to `-11.5%` Code `tok/s` gap versus legacy `v29-turbo` comes from `ja-clean-Q4_K_M` retaining `Q8_0` for dense layers (`+0.535 GB`) and `output.weight` (`+0.182 GB`) — the exact reason `ja-clean` passes all 3 80K 95%CI quality gates while `v29-turbo` fails English. Callers can also override speculative depth per request via flat dotted JSON keys (`"speculative.n_max"` and `"speculative.p_min"`, clamped to `[0, SPEC_NMAX]`): with default `SPEC_NMAX=2`, clients can step down to `"speculative.n_max": 1` on JP prose or `0` to skip drafting entirely; launching with `SPEC_NMAX=3` unlocks `"speculative.n_max": 3` on Code turns (Patch `0005`, verified `+6.2%` on Code).
## 3. Same-Model Comparison

Section 2 changes the engine and the model together. This section keeps the weights fixed, so it shows the effect of the optimizations alone. Values are the median `[min, max]` time per turn in seconds, `n=5` per side.

| Case | Weights | Before | After | Change |
|---|---|---:|---:|---:|
| 10K cold prompt, 200 tokens out | `v29-turbo` | `27.92 [27.70, 28.67]` | `22.79 [22.43, 23.01]` | `-18.4%` |
| 10K cached + `~1.2K` new, 200 tokens out | `v29-turbo` | `9.38 [8.79, 9.43]` | `8.28 [8.12, 8.41]` | `-11.7%` |
| Japanese, thinking off, 256 tokens out | `ja-clean` | `11.75 [11.75, 11.81]` | `9.31 [9.27, 9.48]` | `-20.8%` |
| Japanese, thinking on, 256 tokens out | `ja-clean` | `13.44 [12.71, 13.57]` | `11.92 [11.59, 11.97]` | `-11.3%` |
| Code, thinking off, 256 tokens out | `ja-clean` | `9.54 [9.52, 9.60]` | `8.06 [8.01, 8.16]` | `-15.6%` |

What changed in each group:

- **`v29-turbo` weights (10K rows):** from the build at the start of the `v30` work (F32 activations, `-ub 1024`) to the final `v30` engine with `--act-type bf16`, `-ub 2048`, and `-tb 12`.
- **`ja-clean` weights (short-prompt rows):** from the final `v30` engine with F32 activations and neither `ActiveRows` nor `DraftShort`, to the complete `v30` setup.

Limits of this comparison:

- **Before and after come from separate benchmark sessions** on the same machine within two hours, not from one interleaved ABBA run. The ranges do not overlap in any row.
- **Neither "before" is stock `llama.cpp`.** Both already include MTP speculative decoding, `jp-guard`, and earlier patches.
- **Tool calls are left out** because the two sessions generated different numbers of tokens (`48` vs `85`).

## Reproducing Benchmarks with Public Corpora

```bash
# 1. Build disjoint >=80K-token tune/cert splits from public corpora
#    (e.g. JA Wikipedia / Aozora Bunko, WikiText-2, and llama.cpp source tree)
python3 benchmarks/build_corpora.py \
  --jp-dirs /path/to/public-ja-wiki \
  --en-dirs /path/to/wikitext2 \
  --code-dirs /path/to/llama.cpp/src /path/to/llama.cpp/ggml/src /path/to/llama.cpp/common \
  --out-dir ./corpora

# 2. Grade llama-perplexity --kl-divergence logs with the 95% CI upper bound gate
python3 benchmarks/eval_paired_dnll.py jaclean_bf16 \
  --logs jp=kld_jp.log en=kld_en.log code=kld_code.log \
  --min-tokens 80000 --ctx-len 512 --out grade_jaclean_bf16.json

# 3. Run ABBA (n=5) latency & throughput benchmark.
#    A and B must be different servers: use two URLs, or switch containers with --cmd-a / --cmd-b.
#    (Both URLs default to :8080, which would compare a server with itself.)
python3 benchmarks/abba_bench.py \
  --label-a baseline  --url-a http://127.0.0.1:8080 \
  --label-b candidate --url-b http://127.0.0.1:8081 \
  --repeats 5 \
  --out out/abba_result.json
```
