# Patches, Tuning & Rejected Experiments

[← Back to README](../README.md) · Measured numbers: [benchmarks.md](benchmarks.md)

## Standing on Prior Work vs. Original Contributions

We explicitly separate what comes from upstream/community pioneers from what was engineered originally here:

| Layer | Built on Prior Work (Upstream & Community) | Original Engineering in This Repository |
|---|---|---|
| **Model & JP Fidelity** | `Qwen/Qwen4-35B-A3B` (Alibaba Cloud), `unsloth/Qwen4-35B-A3B-GGUF`, and **`satost112/Qwen4-35B-A3B-ja-clean-GGUF`** (SkillBridge Inc.) — the `ja-clean` fine-tune delivers the `-6.31%` JP PPL gain and base cleanliness. | Opt-in stateful in-place C++ **`jp-guard`** sampler (`patches/0004`), and standalone rule/table builders (`tools/`). |
| **Vulkan / GPU Engine** | `ggml-org/llama.cpp` `b13836` (`--act-type bf16` `#36041`, `--cache-disk`), merged PRs `#36248` (`joelagnel`) & `#36316` (`0cc4m`), plus optional open PRs `#35994` (`nartovm`) & `#36116` (`Vim-01`) **fetched directly from GitHub at Docker build time** (not vendored here). | Custom Vulkan/GLSL kernels (`patches/0002`): **Gated DeltaNet in-place** state update, **`ssm_conv.comp` 2D shared-memory tile** (`-22.8%`), **fused prefill `MOE_WEIGHTED_SUM`** (`-581 ms` to `-780 ms`), **`ActiveRows`** (`Q4_K`/`Q6_K`/`Q8_0`), and target-lossless **`DraftShort 65k`** (`ACT1`, boosting `ja-clean` decode by `+19–21%`). |
| **CPU, Server & Validation** | `llama.cpp` speculative MTP & `per_layer_token_embd=CPU` architecture; bug diagnosis in Issue `#35291` (`MontyMcK`). | **AVX-512F / AVX2 `IQ4_NL` `get_rows`** SIMD + adaptive prefetch (`patches/0003`), original `#35291` `need_n_rs_seq()` fix (`patches/0004`), per-request `"speculative.n_max"`/`"speculative.p_min"` & `n_max==0` early-out (`patches/0005`), `GGML_VK_MAX_NODES_PER_SUBMIT=30` tuning, and strict **80K 95% CI + ABBA `n=5`** falsification harness (reporting rejected experiments honestly). |
| **Optional Gateway & NPU (`npu/`)** | `llama.cpp` reasoning control endpoint; `ROCm/FastFlowLM` `v1.0.18` (MIT, fetched at build time) & `LiquidAI/d1-2B` / `d1-3B` (`FastFlowLM/D1-*-NPU2`, **LFM Open License v1.0**, not bundled). Published ideas on diffs, context pruning, and cache-aware history are listed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#7-ideas-and-references). | Zero-dependency C++17 HTTP proxy (`npu/gateway/`, MIT): rule-based shortening with a stored full copy, JSON tool-envelope handling, byte-stable history for KV reuse, and optional line diffs, NPU scoring, and reasoning watcher. See [npu-hybrid.md](npu-hybrid.md). |

## Hardware & Software Baseline

| Component | Verified Test Hardware / Software |
|---|---|
| **CPU** | AMD Ryzen AI 9 HX 370 (4× Zen 5 `CPU 0-3` @ 5.16 GHz AVX-512F + 8× Zen 5c `CPU 4-11` @ 3.29 GHz) |
| **iGPU** | AMD Radeon 890M (`gfx1150`, RDNA 3.5, 16 CUs, 1024 VGPR/SIMD, 2 MB L2) |
| **NPU *(Optional, `npu/` only)*** | AMD XDNA 2 NPU (`/dev/accel/accel0`, 8 columns, 50 TOPS, `aie2p`, `amdxdna` + host `libxrt-npu2`) |
| **Memory** | 64 GiB DDR5-5600 UMA — measured sustained Vulkan GTT read **`87.00 GB/s`**, `copy_rw 74.31 GB/s` |
| **Graphics Stack** | Linux + Mesa 26.2 (`RADV`, `AMD_VULKAN_ICD=RADV`) |
| **Engine Base** | `ggml-org/llama.cpp` pinned at `0447d8f3f12628cf0277c253d0e3291a64922957` (`b13836`, 2026-12-30) |
| **Build Toolchain** | GCC 15 (`ubuntu:26.04`), CMake + Ninja, `mold` linker (`-fuse-ld=mold`) |

> **Hardware Portability Caveat:** `GGML_VK_DISABLE_MMVQ=1`, `GGML_VK_MAX_NODES_PER_SUBMIT=30`, `-t 4 --cpu-range 0-3`, and `-tb 12 --cpu-range-batch 0-11` are specifically tuned for Ryzen AI 9 HX 370 + Radeon 890M (`gfx1150` RADV) + DDR5 UMA. On discrete GPUs or non-hybrid CPUs, benchmark without `GGML_VK_DISABLE_MMVQ=1` and adjust CPU core pinning accordingly.

## Architecture & Patch Inventory

All modifications are exported as clean unified diffs against `llama.cpp` commit `0447d8f3f12628cf0277c253d0e3291a64922957` in [`patches/`](../patches/):

| Patch | Scope | Summary & Verified Impact |
|---|---|---|
| [`0001-upstream-merged-prs.patch`](../patches/0001-upstream-merged-prs.patch) | Upstream Merged PRs (MIT) | Cherry-picks **only officially merged** upstream `llama.cpp` MIT PRs onto `b13836`: `#36248` (`joelagnel`, server yield-worker wakeup fix) and `#36316` (`0cc4m`, Vulkan radix select for Qwen4 sparse indexer `TOP_K k=512`). *(Optional open PRs `#35994` by `nartovm` & `#36116` by `Vim-01` are NOT vendored here; `docker/Dockerfile` fetches them directly from GitHub by pinned commit SHA + SHA-256 when `APPLY_UPSTREAM_OPEN_PRS=1`.)* |
| [`0002-vulkan-gdn-ssm-moe-activerows.patch`](../patches/0002-vulkan-gdn-ssm-moe-activerows.patch) | Original — Vulkan / GLSL | (1) Gated DeltaNet in-place state update (`s_in_place` packed into `misalign_offsets` bit 24); (2) `ssm_conv.comp` coalesced 2D shared-memory tile (`-22.8%` op time, 80/80 `test-backend-ops` PASS, bit-exact); (3) fused prefill `MOE_WEIGHTED_SUM` shader + `add_alloc_dep` (`-581 ms` to `-780 ms` per 10K prefill, fires 40/40 layers); (4) `ActiveRows` LM-head row-skipping for `Q4_K`/`Q6_K`/`Q8_0` with safe buffer retirement; (5) immutable 2nd `ACT1` **`DraftShort`** table (`GGML_VK_ACTIVE_ROWS_DRAFT_FILE`, target-lossless via rejection sampling). |
| [`0003-cpu-iq4nl-simd-and-quant.patch`](../patches/0003-cpu-iq4nl-simd-and-quant.patch) | Original — CPU / Quantizer | AVX-512F / AVX2 `IQ4_NL` `get_rows` SIMD dequantization + adaptive prefetch (`per_layer_token_embd=CPU`, 281/281 `GET_ROWS` PASS, clean scalar fallback on non-AVX2/AVX-512 hosts); explicit `--tensor-type-file` override support in `llama-quantize`. |
| [`0004-optin-jp-guard-sampler.patch`](../patches/0004-optin-jp-guard-sampler.patch) | Original — Opt-in Sampler | Stateful C++ `jp-guard` sampler with in-place sparse bias, `k_first` top-k preservation, UTF-8/NFC continuation automaton, and code/URL/tool exemptions, plus original `need_n_rs_seq()` fix inspired by Issue `#35291` (`MontyMcK`). **Includes OSS multilingual hardening** (see [jp-guard.md](jp-guard.md)). |
| [`0005-server-speculative-and-draftshort.patch`](../patches/0005-server-speculative-and-draftshort.patch) | Original — Server / Speculative | `DraftShort` toggle around `draft-mtp` (works independently even when `jp-guard` is OFF); per-request `"speculative.n_max"` & `"speculative.p_min"` API overrides with `n_max == 0` early-out; `-np 1` & non-sampling safety guards for target `ActiveRows`. |

### Runtime & Configuration Wins (Included in `docker/compose.yaml`)
- **`--act-type bf16`** (`llama.cpp` upstream `#36041`): **`+23.6%`** prefill throughput and **`+2.6%–8.3%`** decode `cyc/s` with **verified `0.00%` perplexity loss** (`ΔdPPL = +0.006%`, `ΔKLD = +0.00017` on 81,920 tokens).
- **`-ub 4096 -b 4096 -tb 12 --cpu-range-batch 0-11`**: Uses all 12 physical cores (Zen 5 + Zen 5c) during prefill while keeping decode pinned to 4× Zen 5 big cores (`-t 4 --cpu-range 0-3`).
- **`GGML_VK_MAX_NODES_PER_SUBMIT=30`**: Shorter Vulkan command-buffer submission cadence yields **`+1.2%–2.5%`** decode speedup with zero prefill regression.
- **`--cache-disk` + `stop_grace_period: 30s`**: Persists prompt KV/recurrent state across container restarts (`10,210/10,210` tokens restored; cold `25.56s → 5.16s`).

### Falsified / Rejected Experiments (Not Adopted)
For scientific transparency, the following hypotheses were benchmarked on `gfx1150` and explicitly **rejected**:
- **RDNA3 `128×32` `MUL_MAT_ID` tile (`Commit 4a`)**: Regressed prefill by **`+18.4%–19.2%`** (reverted).
- **RDNA3 `128×64` `q8_0×q8_1` tile + L2 remap (`Commit 4c`)**: Regressed prefill by **`+5.5%`** (reverted).
- **Upstream PR `#28507` (AMD scalar FA shared-memory staging)**: Doubled long-context Flash Attention time (`1.24 → 2.58 ms`; reverted).
- **Upstream PR `#25666` (`MMVQ_MAX_DECODE_LIKE_N`)**: Unused under `GGML_VK_DISABLE_MMVQ=1` and slower when `MMVQ=0` (dropped from OSS patches).
- **`LLAMA_NO_PREFETCH_ROWS=1`**: Regressed prefill by **`-0.7%`** (dropped; keep `madvise` prefetch ON).
- **DFlash2 (`n=3, 5, 7`)**: Collapsed `cyc/s` to `7.7–13.5` under MoE verification (`+7 ms/tok` memory wall); lost to built-in MTP across JP, Code, and Tool cases.
- **LoRA multilingual fix (`LPFchan`)**: Slower (~19 tok/s), still leaked Latin words in smoke tests, and `--lora` disables `--cache-disk`.
- **Double-quantized `v29-turbo` (`output.weight` + `blk.8..31.ffn_down_exps` in `Q4_K`)**: Failed the strict 80K-token 95% CI upper bound on English (`CI_hi = +1.71% > 1.50%`), superseded by `satost112/Qwen4-35B-A3B-ja-clean-Q4_K_M`.
- **Adaptive Top-K MoE dynamic expert skipping (`v31` follow-up)**: Skipping low-probability experts in `topk_moe.comp` and `mul_mat_vec*.comp` accelerated Code/Tool decode by `+7.5%–16.5%` (`K_MIN=6, P=0.92` / `K_MIN=5, P=0.90`), but **failed** the 80K-token 95% CI upper bound on both English (`+1.69% [+1.20%, +2.17%]`) and Code (`+1.23% [+0.81%, +1.65%]`). Not adopted into `patches/`.
- **Small-`K` `q8_0` pre-packing shader (`#34187`-style `hc_up_pre` on `gfx1150`)**: Passed F32 exact match (`10/10`) with zero VGPR spills (`24–32 VGPRs`), but measured `-1.0%` main-step throughput on `gfx1150` RADV (hardware-specific no-win; not adopted).
- **Contiguous `Q8_0` Draft LM head + `MOE_GATE_UP_MAX_TOKENS=4`**: Solo `draft_q8_0` gave `+1.2%–2.2%` bit-exact speedup, but in full ABBA `n=5` combined with `gate_up=4`, 5/7 cases showed `no diff` and the pure main-step gain was only `+0.7%` (not worth added patch complexity over `v30`).
- **Probabilistic speculative rejection (`temp=0.7`)**: `no diff` on JP and Code in ABBA `n=5`, with `1.1625×` output-length drift on `tool_call` (not adopted).
- **Cross-token MoE expert deduplication (`batch=3`)**: Profiling showed `15.9–19.5 / 24` (`~80%`) unique experts in early layers (`L00–L02`), leaving too little overlap to amortize sorting/scatter overhead (not adopted).
- **`2 MiB` Hugepages for CPU `per_layer_token_embd` (`11.52 GiB`)**: Risks OOM contention with co-resident NPU memory under 64 GiB UMA (`MemAvailable ~14–16 GiB`; not adopted).
- **Small & Large `d3` decision models on NPU (`FastFlowLM v1.0.18`)**: Small `d3` variants (`d3:edge/lite/nano/mini`) lack `state-once` multi-question sharing (`10–25×` slower on 16-span pruning); large `d3:turbo/ultra` (`26–29 GB`) cannot co-reside with `Qwen4-35B-A3B` in 64 GiB UMA. `d1:2b` and `d1:3b` (`state-once`, `2.00–2.92 GiB`) were chosen instead.
- **NPU scoring as the default for tool outputs (`v31`, and a faster `v32` variant)**: lost to plain rules on 12 synthetic agent tasks (`727 s` and `716 s` vs `675 s`) and passed fewer of them. Kept as optional modes `C` and `D`.
- **Line diffs for repeated commands by default**: `27.0 s → 0.9 s` on one repeated test log, but the model answered wrongly in 3 of 3 runs with reasoning off and missed a still-failing test in 1 of 6 cases with it on. Optional. See [section 5.3](benchmarks.md#53-repeated-command-as-a-diff).
- **Two-question calibration for `d1:2b`**: no effect on the 50-case set (`41.71%` vs `41.73%` removed, `0` drops either way). Off by default.
- **Calibrated score thresholds per output type**: on hold. Our rule needs 59 labelled sections per type, and the largest group had 17. The code accepts a threshold file, but none is provided.
- **Automatic request routing with `d1:2b`**: off by default. With hand-picked routes, median time fell from `11.3 s` to `6.1 s`, but all of it came from capping reasoning tokens, which any client can do with `"reasoning_budget_tokens"`. Lowering `"speculative.n_max"` from 2 to 1 did not help.
- **Ending the model's reasoning early by default**: too little evidence (2 matching cases of the 200 we require). See [section 5.4](benchmarks.md#54-reasoning-watcher).
