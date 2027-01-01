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

## 4. Optional XDNA 2 NPU Hybrid (`d1:2b` / `d1:3b`) & UMA Contention

> These are `v31` results, where the NPU scored every long tool output. In `v32` that is mode `C`; the default is now [rules only](#5-tool-output-gateway-v32).

Measured on the same Ryzen AI 9 HX 370 host with the opt-in [`npu/`](npu-hybrid.md) stack (`ROCm/FastFlowLM v1.0.18` on `/dev/accel/accel0` + `npu/gateway/` C++17 proxy on `:8081` forwarding to `v30` `qwen4` on `:8080`).

> **Scope & Provenance Note:** These results apply only to agent turns with long, noisy `role: "tool"` outputs and were measured on local synthetic agent suites (50-case pruning, 10-case zero-keyword adversarial `adv10`, 18-case stratified ABBA E2E, and 5-turn KV prefix reuse), not an external benchmark such as SWE-bench. These suites are not included in this repository. `d1:2b`/`d1:3b` weights are governed by **LFM Open License v1.0** (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#5-opt-in-xdna-2-npu-runtime--decision-models-not-bundled)).

### 4.1 Tool-Output Pruning Recall & 18-Case Stratified ABBA E2E (Cold NPU, `fail_open_errors=0`)

| Setup | Co-Resident RAM (`MemAvail`) | 50-Case Drops (`fk=1` / `fk=0`) | 50-Case Noise Cut (`JP` / `Ctrl`) | `adv10` Drops (`JP 5`) | NPU Median (`tok/s`) | 18-Case ABBA E2E (`raw → pruned`, len ratio, `ans_recall`) |
|---|---:|---:|---:|---:|---:|---:|
| `d1:2b` v1 (`th=0.20`, pre-template-seg) | `2.00 GiB` | `5/50` FAIL | `62.3%` (`ja 43.2%`) | — | `940 ms` (`7,048`) | `1.502×` (`288.95s → 192.42s`, `0.928×`, `0.843 → 0.759`) |
| **`d1:2b` v2.1 (`th=0.15, rp=2/1.65`)** *(Default)* | **`2.00 GiB`** (`16.72 GiB`) | **`1/50` / `1/50`** (`0/17` JP) | **`69.0%`** (`ja 69.1%`, `ctrl 34.5%`) | `1/10` (`ja 0/5`) | **`1,152 ms` (`6,091`)** | **`1.584×`** (`284.31s → 179.52s`, `1.031×`, `0.833 → 0.778`*) |
| **`d1:3b` v2 (`th=0.25`)** *(High-Recall)* | `2.92 GiB` (`16.85 GiB`) | **`0/50`** (`th=0.15 fk=0: 0/50`) | `58.1%` (`ja 60.7%`, `ctrl 20.8%`) | `1/10` (`th=0.15: 0/10`) | `2,744 ms` (`2,545`) | **`1.334×`** (`285.06s → 213.63s`, `1.032×`, `0.857 → 0.806`*) |

*\*Notes: Excluding the single dropped case on `d1:2b` v2.1 (`1.0 → 0.0`), the remaining 17 cases matched `0.824 → 0.824`. On `d1:3b` v2, zero required spans were dropped; the `ans_recall` delta came from two `max_tokens=200` truncation boundary shifts. Worst-case `d1:3b` latency was `6,540 ms` at `16,274` input tokens, covered safely by `--npu-timeout-ms 10000`.*

### 4.2 5-Turn KV Prefix Preservation (`10K` System + 4 Tool Turns, Cold NPU Included)

| Strategy | Min Prefix Reuse (`T2–T5`) | Prompt Tokens Computed (`T2–T5`) | Cold NPU Time | Wall Time (`T2–T5`) | vs `raw_append` |
|---|---:|---:|---:|---:|---:|
| `raw_append` (`v30` direct) | `1.0021` | `26,613` | `0.0 ms` | `57.77 s` | Baseline |
| **`pre_prefill_prune` (`npu/gateway/` + `d1:2b`)** | **`1.0035`** | **`9,374` (`-64.8%`)** | `4,390.8 ms` | **`30.94 s`** | **`-46.4%` (`1.867×`)** |
| `post_hoc_compact` *(control)* | `0.4367` *(broken)* | `34,872` | `0.0 ms` | `73.21 s` | `+26.7%` slower |
| `proxy_reprune_trap` *(uncached control)* | `0.8769` *(broken)* | `28,116` | `3,551.8 ms` | `62.36 s` | `+7.9%` slower |

### 4.3 DDR5-5600 UMA Bandwidth Contention (`n=5`, `d1:2b` × `Qwen4-35B-A3B`, `0` Errors)

| Case | `npu_idle` Median | `npu_sequential` (`NPU → iGPU`) | `npu_concurrent` (`NPU // iGPU`) | Verdict |
|---|---:|---:|---:|---|
| `agent_10k_cold` (`pp_tps` / `tok/s`) | `605.4` / `27.30` | `606.2` / `28.36` (`no diff`) | **`393.3 (-35.0%)` / `14.40 (-47.3%)`** | Sequential clean / Concurrent collapses |
| `jp_thinkoff` (`tok/s` / `cyc/s`) | `28.66` / `12.25` | `28.67` / `12.26` (`no diff`) | **`15.49 (-46.0%)` / `6.62 (-45.9%)`** | Sequential clean / Concurrent collapses |
| `code_thinkoff` (`tok/s` / `cyc/s`) | `33.83` / `13.27` | `34.18` / `13.41` (`no diff`) | **`18.18 (-46.3%)` / `7.13 (-46.3%)`** | Sequential clean / Concurrent collapses |
| NPU `d1:2b` latency | — | `831.7 ms [830.4, 858.0]` | `877.8 ms (+5.5%)` | XDNA 2 wins UMA arbitration |

### 4.4 v0 vs v31 (Everything On)

Measured on 2027-01-01, `n=5` per side after a discarded warm-up. Values are median `[min, max]` client wall time in seconds, at `temperature=0`.

- **`v0`**: unmodified `llama.cpp` release `b13759`, official `UD-Q4_K_M` weights, built-in MTP (`n_max=2`), `-ub 1024`, `-t 4`. No patches, `jp-guard`, `ActiveRows`, `DraftShort`, or NPU.
- **`v31`**: `v30` (`ja-clean-Q4_K_M`, BF16, `jp-guard`, `ActiveRows`, `DraftShort`) plus NPU pruning with `d1:2b` (`th=0.15, rp=2/1.65`).

| Case | `v0` | `v31` | Change |
|---|---:|---:|---:|
| **5-turn agent session** (10K prompt + 4 tool outputs, 64 tokens out per turn) | `99.29 [98.93, 99.83]` | **`50.84 [50.64, 51.87]`** | **`-48.8%`** (`1.95×`) |
| Turn 1 of that session only (10K cold, no tool output) | `24.84 [24.65, 25.10]` | `19.09 [18.97, 19.20]` | `-23.1%` |
| Japanese, thinking off, 256 tokens out | `13.39 [12.78, 13.49]` | `9.80 [9.06, 10.14]` | `-26.8%` |
| Japanese, thinking on, 256 tokens out | `11.62 [11.59, 11.77]` | `11.52 [11.15, 11.66]` | `no diff` (ranges overlap) |
| Code, thinking off, 256 tokens out | `9.47 [8.88, 9.50]` | `8.18 [8.15, 8.90]` | `-13.6%` (ranges touch) |
| Code, thinking on, 256 tokens out | `11.47 [10.88, 11.55]` | `8.90 [8.38, 8.93]` | `-22.4%` |

The session total for `v31` includes `4.48 s` of NPU time. Pruning cut the prompt tokens computed from `36,791` to `20,209`, with no NPU fallbacks in 20 calls.

Limits of this comparison:

- **The weights differ** (official vs `ja-clean`), so the generated text differs too. Output token counts are identical.
- **All `v31` runs came before all `v0` runs**, in one hour on the same machine, not interleaved as ABBA.
- **The first short-prompt run on each side reused a cached prompt**, which accounts for the lowest value in most ranges.
- **Answer quality was not scored here.** See section 4.1 for what pruning costs in recall.

## 5. Tool-Output Gateway (v32)

Measured on 2027-01-01 on the same machine, with the `v30` server on `:8080`. See [npu-hybrid.md](npu-hybrid.md) for what each mode does.

### 5.1 Agent Tasks

12 synthetic tasks with several turns and real tool calls in a local sandbox: fixing code and rerunning tests, searching logs in Japanese and English, reading web pages, and editing files. Each mode ran every task 3 times, one at a time, in rotating order.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/gateway-dark.svg">
    <img src="images/gateway-light.svg" width="520" alt="Total seconds for 12 tasks, 3 runs each. No gateway 1,002. v31 NPU scoring 727. v32 NPU scoring 716. v32 rules only, the default, 675.">
  </picture>
</p>

| Mode | Total time | Median task | Prompt tokens computed | Tool calls | Passed | NPU time |
|---|---:|---:|---:|---:|---:|---:|
| `A`: no gateway | `1,001.9 s` | `23.67 s` | `308,914` | `105` | `36/36` | — |
| **`B`: rules (default)** | **`674.8 s` (`1.48×`)** | **`17.26 s`** | **`114,161` (`-63.0%`)** | `111` | **`36/36`** | **`0 s`** |
| `C`: `v31` NPU scoring | `727.2 s` (`1.38×`) | `21.83 s` | `105,336` | `122` | `34/36` | `64.1 s` |
| `D`: `v32` NPU scoring | `716.2 s` (`1.40×`) | `17.33 s` | `102,798` | `114` | `35/36` | `24.6 s` |

- **Half of the tasks got faster.** With rules, six tasks ran 1.4 to 3.0 times as fast. The other six took between 7% less and 9% more time, because the gateway cut little or nothing that the model had to read.
- **The model rarely needed the full text.** With rules it went back to the stored copy 2 times for 41 cuts.
- **Both failures in mode `C` were the same task.** The line with the answer was cut, and `v31` leaves no path to the full text.

### 5.1b Holdout Web & Instruction-Tool Suite (`v32.1`)

To check real-world agent payload shapes not covered by the 12 tasks above, we ran a separate 10-task synthetic holdout suite (`n=2` ABBA, 20 trials per mode, unique per-trial session nonces to prevent cross-trial `--cache-disk` reuse): 4 search-result arrays (`<untrusted_tool_result>` + 16–18 JSON items in `data.web[]`, allowing `web_search → web_extract` follow-ups), 4 single-line 13–15 KB web page extracts (`<untrusted_tool_result>` + `results[].content`), and 2 large instruction/schema tools (`skill_view` and `tool_describe`, which must pass through unchanged).

| Subset (trials per mode) | `A`: no gateway | `v32.1` rules (`t0+t2+rules`) | Change | Passed (`A` / rules) |
|---|---:|---:|---:|---:|
| **Pruned web tasks (8 tasks, 16 trials)** | **`273.5 s`** (`88,665` tok, `21` tools) | **`209.9 s`** (`35,895` tok, `19` tools) | **`1.30×`** (`-23.2%`, `-59.5%` tok) | **`16/16` / `16/16`** |
| — `web_search` (4 tasks, 8 trials) | `167.9 s` (`53,677` tok) | `120.7 s` (`19,968` tok) | `1.39×` (`-62.8%` tok) | `8/8` / `8/8` |
| — `web_extract` (4 tasks, 8 trials) | `105.6 s` (`34,988` tok) | `89.2 s` (`15,927` tok) | `1.18×` (`-54.5%` tok) | `8/8` / `8/8` |
| Protected instruction tools (2 tasks, 4 trials) | `94.4 s`* (`27,077` tok) | `67.6 s` (`27,138` tok) | `~1.00×` excl. outlier* | `4/4` / `4/4` (`0` stubs) |
| All 10 tasks combined (20 trials) | `367.9 s`* (`115,742` tok) | `277.5 s` (`63,033` tok) | `1.33×`* (`-45.5%` tok) | `20/20` / `20/20` |

*\*Outlier disclosure: one `A` run on bypassed `skill_view` took `47.17 s` (the other three runs across `A` and rules took `18.84–19.51 s` on identical token counts). Because that single stochastic spike accounts for 31% of the 10-task gap, the **8 pruned web tasks (`1.30×`, `-59.5%` prompt tokens)** are the primary figure.*

- **Format & line-cap checks:** In direct `/gateway/prune` probes, `web_extract` shrank by `-78.2%` (`16,685 → 3,644` chars) and `web_search` by `-70.3%` (`9,312 → 2,768` chars) while preserving `<untrusted_tool_result>` open/close tags; `skill_view` passed byte-identically (`14,567 → 14,567`). Across all 19 stored `.txt` files created in the live run, the longest line was `1,016` characters (`<= 1,800` limit, `0` simulated 2,000-char truncations). The model needed `0` re-reads in this run (fallback `read_file` recovery was verified in the harness self-test and C++ unit/E2E suite).

### 5.2 Required Details Kept

The same 50 synthetic tool outputs as in section 4.1, without the language model. "Dropped" means a string needed for the answer was missing after shortening.

| Mode | Dropped | Text removed | NPU calls | Median NPU time |
|---|---:|---:|---:|---:|
| **Rules** | **`0/50`** | `55.7%` | `0` | — |
| `v31` NPU scoring | `1/50` | `67.6%` | `50` | `1,145 ms` |
| `v32` NPU scoring | `0/50` | `51.0%` | `34` | `674 ms` |

With 0 drops in 50 cases, the true rate could still be as high as 5.8% (one-sided 95% bound). On the 10 adversarial cases both `v32` modes dropped nothing because they left all 10 unchanged.

### 5.3 Repeated Command as a Diff

**Off by default, because the model misreads some diffs.** No diff was used in the agent tasks above, so this feature has no part in their results.

Speed, with a 400-line test log that is produced twice with one changed line (median of 3 runs, second turn only, reasoning off):

| | Time | Prompt tokens computed | Correct answers |
|---|---:|---:|---:|
| Full output | `27.01 s` | `13,638` | `3/3` |
| Diff | `0.94 s` | `228` | **`0/3`** |

With the diff, the model reported the removed line as the current error.

We then tried the published code with reasoning on: one 160-line test log and six different reruns, one run each. The model had to list every failing test in the last run.

| | Correct | Wrong | Ran another command instead of answering |
|---|---:|---:|---:|
| Full output | `5` | `0` | `1` |
| Diff | `4` | `1` | `1` |

The wrong answer listed a new failure but left out a test that had failed before and was still failing. A diff does not show unchanged lines, so the model has to remember them. The gateway never sends a diff when a request turns reasoning off.

### 5.4 Reasoning Watcher

`d1:2b` reads the reasoning every 256 tokens and can end it early.

| Test | Times it fired | Result |
|---|---:|---|
| 40 ordinary questions, log only, trigger level 3.0 | `0` | 39 finished before the first check |
| 16 hard problems, log only | `2` | Stopping at that point gave the same answer in both cases *(note: one calibration problem scored `0.83` in an earlier tail probe but `0.48` under the live 1,500-token window — a potential miss)* |
| 16 hard problems, active | `1` | That problem: `1,982 → 1,554` reasoning tokens, `69.3 → 66.7 s`. All 16: median time `-1.0%`, `15/16` correct with and without it |
| 1 problem, trigger level lowered from 1.5 to 1.0 | `1` | `42.5 → 31.7 s`, same answer. At the default level it did not fire in this setup |

Two matching cases say little about the error rate: the 95% interval for agreement is 16% to 100%.

To probe broader thresholds without guessing, we also ran two follow-up checks in `v32.1`:

1. **Optional closing message (`reasoning_budget_message`, 3-condition paired test, `n=1` per condition × 3 problems):** On `lt_15` (EN, stop at 1,536 chunks), adding a short closing prompt eliminated post-stop re-derivation (`54 → 2` content tokens, `52.9 → 50.3 s`). On `lt_10` (EN, stop at 512), it was slower (`26.7 → 32.8 s`) because prefilling the injected prompt added `~1.1–1.4 s` and the answer grew longer (`184 → 243` tokens). On `lt_03` (JA, stop at 768), both conditions behaved identically (`792` vs `791` chunks, `1,212` vs `1,191 ms`) because `llama-server`'s `--jp-guard-rules` overrides the closing message on Japanese prompts. `WATCH_END_MESSAGE` therefore defaults to `none` (opt-in `auto` or custom text, `active` mode only).
2. **Offline 256-token cutoff ROC replay (51 cutoff points across the 16 hard-problem shadow traces, `0/51` UTF-8 replacement chars `U+FFFD`):** Evaluating single-step triggers `d1_prob >= threshold` gave peak agreement of `8/9` (`88.9%`, 95% CI `[51.8%, 99.7%]`, mean `+9.6 s` saved) at `0.40`, dropping to `6/8` (`75.0%`) at `0.50`. At `0.60` and `0.70`, agreement was `5/6` (`83.3%`) and `4/5` (`80.0%`) while mean wall time turned **negative (`-2.4 s` and `-4.8 s` slower)** because late stops triggered long post-stop explanations (`lt_14`) or premature wrong answers (`lt_03` at 512 chunks). *(Methodological notes: 5 of 51 replay points finished naturally just before their cutoff due to minor decode variance, including the sole `>=0.80` point `lt_10@768` and `lt_02@1024`; all 51 points ran with `watch_end_message="auto"`; live CUSUM `H=1.5` avoids single-step false positives like `lt_03@512` but fires even later with less room to save time.)*

The watcher remains off by default.

### 5.5 Limits

- **The tasks are synthetic**, were written for this project, and are not in this repository. Expect different gains on your own work.
- **Passing was scored by pattern matching.** In the first of the three runs the patterns rejected correct answers written as `4,200` or in bold. We fixed them and rescored every mode the same way. Before that, the counts were `34`, `35`, `32`, and `34` of 36 for `A` to `D`.
- **The first run used an earlier gateway build.** The last two runs, on one build, gave `1.64×` for rules (`668.1 → 408.6 s`) and `1.46×` for `D`.
- **The published code is not byte-for-byte identical to the `5.1` build.** The 12-task suite in section 5.1 was measured on the `v32.0` build before cleanup and `v32.1` format hardening; the 10-task holdout web/instruction suite in section 5.1b was measured live on the `v32.1` logic, and the published code in `npu/gateway/` passes all unit and 17 E2E checks (`make -C npu/gateway clean all test`). The default also keeps line diffs off for repeated commands (which the `5.1` build allowed but never triggered in those 12 tasks). The 12-task suite was not re-run after the `v32.1` additions.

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
