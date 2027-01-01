# Qwen4-35B-A3B on Ryzen AI 9 HX 370 / Radeon 890M

`llama.cpp` patches, a Docker build, and benchmark tools for running **Qwen4-35B-A3B** on an AMD laptop or mini-PC with an integrated GPU (Vulkan / RADV) and 64 GiB of shared DDR5 memory.

- **Faster turns on the same model:** 12–18% less time with a 10K-token context, and 11–21% less with a short prompt.
- **Quality checked:** perplexity stays within the set limits for Japanese, English, and code.
- **Optional gateway for coding agents:** shortens long tool outputs before the model reads them. 12 synthetic agent tasks took 675 s instead of 1,002 s (`1.48×`), with no NPU needed. Shortening can hide details. See [the results](#agent-tasks-with-long-tool-outputs).
- **The cost:** the adopted model is larger than the one in the previous build (`v29-turbo`), so code generation is 9–12% slower than that build.

> [!NOTE]
> This repository contains patches, source code, scripts, and configuration only: no model weights, generated tables, binaries, or corpora.

<details>
<summary><b>日本語サマリー</b></summary>

- **内容**：Ryzen AI 9 HX 370 / Radeon 890M / 64 GiB DDR5-5600 で `Qwen4-35B-A3B` を動かすための、`llama.cpp`（`b13836`）用パッチ、Docker ビルド、ベンチマーク一式です。
- **速くなった点**：同じモデルで比べた 1 ターンの所要時間は、10K トークンの文脈で `12〜18%`、短いプロンプトで `11〜21%` 短くなりました。比較の起点は素の `llama.cpp` ではなく、MTP と一部のパッチを適用済みの状態です。
- **遅くなった点**：品質を優先して、旧構成 `v29-turbo` より大きいモデルに替えました。そのため `v29-turbo` 比では、10K プロンプトの読み込みは `31%` 速い一方、コード生成は `9〜12%` 遅くなっています。
- **品質**：81,920 トークンの perplexity 評価で、日本語・英語・コードのいずれも基準内でした（公式モデル比 `-6.31%` / `+0.65%` / `+0.51%`、低いほど良い）。
- **既定で OFF の機能**：`jp-guard`、`ActiveRows`、`DraftShort` は、手元でテーブルを生成してから有効にします。`v30` の速度は 3 つとも有効にした構成の値なので、Quickstart の既定構成とは一致しません。
- **オプション（ツール出力ゲートウェイ `npu/`）**：コーディングエージェントの長いツール出力を、モデルが読む前に短くする C++17 プロキシです。`v32` から規則だけで動くのが既定になり、NPU も追加モデルも要りません。合成した 12 種類のエージェント作業（各 3 回）の合計時間は `1,002 秒` から `675 秒`（`1.48 倍`、速くなったのは 6 作業で残りは 10% 未満の変化）、別途の Web 検索・ページ取得 8 作業（各 2 回）では `273.5 秒` から `209.9 秒`（`1.30 倍`・入力 `-59.5%`、全件合格）になりました。`v32.1` ではスキル定義・ツール仕様の無条件保護、`<untrusted_tool_result>` 外枠の保持、長大な 1 行出力の 1,800 字折り返しにも対応しています。
- **ゲートウェイの注意点**：短縮によって細部が見えなくなることがあります。省いた全文は `~/.local/state/npu-gateway` に平文で 14 日間保存され、秘密情報を含む可能性があります。安全や法務に関わる作業では `X-NPU-Prune: 0` で無効にしてください。
- **NPU（任意）**：`ROCm/FastFlowLM`（MIT）と `LiquidAI d1:2b / d1:3b`（**LFM Open License v1.0・年商 $10M 未満は無償**）を使い、ツール出力の採点や、思考の長引きの見張り（実験的）ができます。採点は規則だけの方式より遅かったため、既定から外しました。詳細は [docs/npu-hybrid.md](docs/npu-hybrid.md) を参照してください。
- **先行成果**：`llama.cpp` コミュニティ、Qwen、Unsloth、SkillBridge Inc.（`satost112`）、AMD ROCm FastFlowLM、Liquid AI の成果を土台にしています。独自実装との切り分けは [docs/patches.md](docs/patches.md) と [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) に記載しています。

</details>

## Results

### Speed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/turn-dark.svg">
    <img src="docs/images/turn-light.svg" width="520" alt="Seconds per turn before and after, same model weights. 10K cold prompt: 27.9 to 22.8. 10K cached: 9.4 to 8.3. Short Japanese prompt, thinking off: 11.8 to 9.3. Thinking on: 13.4 to 11.9. Short code prompt: 9.5 to 8.1.">
  </picture>
</p>

Each pair uses the same weights, prompt, and output length, with the median of 5 runs. The 10K pairs use the `v29-turbo` weights and the short-prompt pairs use `ja-clean`. "Before" is not stock `llama.cpp`: it already includes MTP and some of the patches, so the chart shows only what the later optimizations added. See [how each pair was measured](docs/benchmarks.md#3-same-model-comparison).

With `--cache-disk`, restoring a 10K-token context after a container restart takes 5.16 s instead of 25.56 s.

> [!IMPORTANT]
> - **Changing the model gave some speed back.** `v30` also moved from the smaller `v29-turbo` weights to `ja-clean` for quality. Overall, `v30` still reads a 10K prompt 31% faster than `v29-turbo`, but writes code 9–12% slower. See the [full comparison](docs/benchmarks.md#2-final-head-to-head-abba-n5-perf_logger-off).
> - **The default Quickstart is not the measured setup.** `v30` was measured with `jp-guard`, `ActiveRows`, and `DraftShort` enabled. All three are off until you [generate their tables](#3-optional-generate-the-feature-tables).

#### Agent tasks with long tool outputs

`v32` adds rules that shorten tool outputs in the optional [gateway](docs/npu-hybrid.md). They beat the NPU scoring used in `v31`, so they are now the default there.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/gateway-dark.svg">
    <img src="docs/images/gateway-light.svg" width="520" alt="Total seconds for 12 tasks, 3 runs each. No gateway 1,002. v31 NPU scoring 727. v32 NPU scoring 716. v32 rules only, the default, 675.">
  </picture>
</p>

- **Six of the 12 tasks got faster**, by 1.4 to 3.0 times. The other six changed by less than 10% either way.
- **All 36 runs passed with rules**, the same as without the gateway. This is after [a scoring fix](docs/benchmarks.md#55-limits) applied to every mode.
- **Holdout web & instruction-tool check (`v32.1`):** On a separate 10-task synthetic suite using `<untrusted_tool_result>` JSON wrappers, 13–15 KB single-line extracts, and 2 protected instruction/schema tools (`n=2`), all `20/20` runs passed (`1.30×` across the 8 pruned web tasks, `-59.5%` prompt tokens, `0` truncated saved lines, and `0` stubs on instruction tools).
- **The tasks are synthetic** and are not included in this repository. Your own gains depend on how long and repetitive your tool outputs are.

See [all the measurements and limits](docs/benchmarks.md#5-tool-output-gateway-v32).

#### From v0 to v31, with everything on

`v0` is the starting point: an unmodified `llama.cpp` release (`b13759`) with the official `UD-Q4_K_M` model and its built-in MTP. `v31` is `v30` with every option on, plus [NPU scoring of tool outputs](docs/npu-hybrid.md#scoring-tool-outputs-on-the-npu) with `d1:2b`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/v0-v31-dark.svg">
    <img src="docs/images/v0-v31-light.svg" width="520" alt="Seconds per task, v0 and v31. 5-turn agent session: 99.3 to 50.8. Japanese, thinking off: 13.4 to 9.8. Japanese, thinking on: 11.6 to 11.5, no clear change. Code, thinking off: 9.5 to 8.2. Code, thinking on: 11.5 to 8.9.">
  </picture>
</p>

Median of 5 runs each, with the same prompts and output lengths. The model weights differ, so this compares complete setups, not the engine alone.

- **The NPU helps only the agent session**, where tool outputs are long and noisy. Short prompts skip it.
- **Pruning can lose details.** In a separate 18-task test, answer recall fell from 0.833 to 0.778.
- **The agent session is synthetic** and is not included in this repository.

See [all the measurements](docs/benchmarks.md#44-v0-vs-v31-everything-on).

### Quality

Perplexity change against the official `UD-Q4_K_M` model, over 81,920 tokens per domain. Lower is better. To pass, the upper end of the 95% confidence interval must stay within the limit.

| Domain | Change [95% CI] | Limit | Result |
|---|---:|---:|:---:|
| Japanese | −6.31% [−6.85%, −5.77%] | +2.0% | Pass |
| English | +0.65% [+0.19%, +1.12%] | +1.5% | Pass |
| Code | +0.51% [+0.12%, +0.90%] | +1.5% | Pass |

The Japanese gain comes from the [`ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF) model by SkillBridge Inc. `v29-turbo` missed the English limit, which is why it was replaced.

Full tables, measurement conditions, and reproduction steps are in [docs/benchmarks.md](docs/benchmarks.md).

## How it works

The CPU and GPU share the same memory, so work can be split by what each does best. The CPU looks up the large per-layer embedding table; the GPU runs the model layers. The four-digit numbers are the patches that change each step.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/pipeline-dark.svg">
    <img src="docs/images/pipeline-light.svg" width="520" alt="One generation step. The CPU looks up per-layer embeddings (patch 0003), the GPU runs 40 model layers (0001, 0002) and the LM head (0002), and the CPU samples the token (0004, optional). The loop repeats with speculative drafts (0005). Both share 64 GiB of DDR5.">
  </picture>
</p>

| Patch | Origin | What it does |
|---|---|---|
| [`0001`](patches/0001-upstream-merged-prs.patch) | Upstream | Backports two merged `llama.cpp` PRs: a server wakeup fix and a faster Vulkan top-k |
| [`0002`](patches/0002-vulkan-gdn-ssm-moe-activerows.patch) | Original | Speeds up the Vulkan shaders for DeltaNet, convolution, and MoE; lets the LM head skip vocabulary rows |
| [`0003`](patches/0003-cpu-iq4nl-simd-and-quant.patch) | Original | Speeds up embedding lookup with AVX-512 / AVX2 |
| [`0004`](patches/0004-optin-jp-guard-sampler.patch) | Original | Adds `jp-guard`, an optional sampler that keeps other languages out of Japanese text |
| [`0005`](patches/0005-server-speculative-and-draftshort.patch) | Original | Adds `DraftShort` and per-request control of speculative decoding |

The largest runtime setting is upstream's `--act-type bf16`: **+23.6%** prefill throughput with no meaningful change in perplexity. See [docs/patches.md](docs/patches.md) for implementation details, tuning flags, credits, and the experiments that did not work.

### Speculative decoding with `DraftShort`

The model's built-in MTP head guesses the next tokens, and the full model checks them in one pass. `DraftShort` makes the guess cheaper by scoring only 65,536 of the 248,320 vocabulary rows.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/draftshort-dark.svg">
    <img src="docs/images/draftshort-light.svg" width="520" alt="The MTP head drafts up to 2 tokens by scoring 65,536 rows. The full model verifies them against all 248,320 rows. Accepted guesses are kept; rejected ones are replaced by the full model's token.">
  </picture>
</p>

A poor guess costs speed, not quality: the full model decides every token, so `DraftShort` does not change the output distribution. Target `ActiveRows` is different. It also shrinks the *verify* step's vocabulary, which is why it is tied to `jp-guard` and used only for Japanese requests.

## Quickstart

You need Linux with Docker Compose and access to `/dev/dri`. The defaults are tuned for the HX 370 and 890M; on other hardware, see the [portability notes](docs/patches.md#hardware--software-baseline) first.

### 1. Download a model

```bash
mkdir -p docker/models docker/shader-cache docker/cache-disk
```

Place `Qwen4-35B-A3B-ja-clean-Q4_K_M.gguf` in `docker/models/`. Both sources are Apache-2.0:

- [`satost112/Qwen4-35B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF): recommended, and the default
- [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the official base model; set `MODEL_PATH=/models/<file>.gguf` to use it

### 2. Build and run

```bash
cd docker
CPU_ARCH=native docker compose up -d --build
curl -sf http://127.0.0.1:8080/health
```

The build fetches `llama.cpp` at a pinned commit and applies the patches. It also downloads two open upstream PRs, checked by SHA-256; set `APPLY_UPSTREAM_OPEN_PRS=0` to leave them out.

### 3. Optional: generate the feature tables

No prebuilt `.bin` tables are shipped. With the server from step 2 running, generate them from the repository root. For the corpora in (A), see [step 1 of the benchmark guide](docs/benchmarks.md#reproducing-benchmarks-with-public-corpora).

```bash
# (A) Target-lossless DraftShort 65k table (works without jp-guard)
python3 tools/gen_draft_vocab.py \
  --url http://127.0.0.1:8080 \
  --tune-jp ./corpora/tune_jp.txt \
  --tune-en ./corpora/tune_en.txt \
  --tune-code ./corpora/tune_code.txt \
  --sizes 65536 --out-dir ./docker

# (B) Opt-in jp-guard rules + ActiveRows table (single-user -np 1 Japanese mitigation only)
python3 tools/gen_jp_guard_rules.py \
  --model ./docker/models/Qwen4-35B-A3B-ja-clean-Q4_K_M.gguf \
  --out ./docker/jp_guard_v1.bin \
  --active-rows-out ./docker/active_rows_v1.bin
```

Uncomment the matching volume mounts in `docker/compose.yaml`, then restart with the features you want:

```bash
cd docker
# DraftShort only
GGML_VK_ACTIVE_ROWS_DRAFT_FILE=/config/draft_rows_65536.bin docker compose up -d

# DraftShort + jp-guard + ActiveRows
GGML_VK_ACTIVE_ROWS_DRAFT_FILE=/config/draft_rows_65536.bin \
JP_GUARD=1 GGML_VK_ACTIVE_ROWS_FILE=/config/active_rows_v1.bin docker compose up -d
```

## Optional features

All optional features are off by default. The two row tables require a single slot (`-np 1`, the default).

| Feature | Use it for | Changes output? | Requires |
|---|---|:---:|---|
| `DraftShort` | Faster decoding in any language | No | Draft table |
| `jp-guard` | Keeping stray Chinese, English, and other scripts out of Japanese text | Yes | Rules file |
| `ActiveRows` | Faster decoding of Japanese requests | Yes | Row table and `JP_GUARD=1` |
| [Tool-output gateway](docs/npu-hybrid.md) | Coding agents with long tool outputs | Yes *(details can be hidden)* | `npu/compose.npu.yaml`; stores full outputs on disk |
| [NPU scoring and reasoning watcher](docs/npu-hybrid.md#optional-use-the-npu) | Experiments on an XDNA 2 NPU | Yes | The gateway, an XDNA 2 NPU, host XRT (**`d1` weights: LFM Open License v1.0**) |

`jp-guard` is meant for single-user Japanese use. It is not a content filter or a safety mechanism, and it can suppress rare loanwords or foreign names. Send `"jp_guard": false` to turn it off for one request. See [docs/jp-guard.md](docs/jp-guard.md) for its exact scope.

The gateway's rules dropped no required detail in 50 test cases, but that does not rule out losses on your data. Do not use it for safety-critical, legal, medical, security-audit, or exact-diff work. Send `X-NPU-Prune: 0` to skip it for one request, or connect directly to `:8080`.

The NPU features download Liquid AI's `d1:2b` or `d1:3b` model, which is **not** MIT or Apache-2.0. The **LFM Open License v1.0** is free for research, non-commercial use, and companies under **$10M USD** aggregate annual revenue (including 50%+ affiliated entities). Nothing is downloaded unless you start the `npu` profile.

## Security warnings

1. **No Authentication or TLS:** `llama-server` (`:8080`), and the optional gateway (`:8081`) and `flm` (`:52625`), have **no built-in auth or TLS**. Keep all host mappings restricted to `127.0.0.1` unless placed behind an authenticated TLS reverse proxy.
2. **Least-Privilege Device Access:** Pass only `--device /dev/dri` for iGPU (and `/dev/accel/accel0` + `IPC_LOCK` + `memlock=-1` for the NPU); never use `--privileged`.
3. **Stored Tool Outputs:** The optional gateway keeps full tool outputs as plain text in `~/.local/state/npu-gateway` for 14 days, readable only by your user. They can contain secrets. See [Stored data](docs/npu-hybrid.md#stored-data).
4. **Shell Execution (`benchmarks/abba_bench.py`):** `--cmd-a` and `--cmd-b` invoke `subprocess.check_call(..., shell=True)` — pass only trusted local commands.

## License & attribution

- Repository code, patches, scripts, and documentation: **[MIT License](LICENSE)** (`Copyright (c) 2026 Kaikei-e`).
- Upstream engines, cherry-picked PRs, models, and external dataset notices: **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)**.
- Optional NPU features (`npu/`): Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM).
