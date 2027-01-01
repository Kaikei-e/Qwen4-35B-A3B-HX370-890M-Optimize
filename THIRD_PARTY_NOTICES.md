# Third-Party Notices and Attribution

This project stands on the shoulders of the `llama.cpp`, `Qwen`, `Unsloth`, `SkillBridge`, `ROCm/FastFlowLM`, and `Liquid AI` communities. We aim to credit every upstream contributor accurately and distinguish clearly between upstream/community code and original work in this repository.

**Source-Only Distribution:** This repository redistributes **only** MIT-licensed patches, original C++17 proxy source code (`npu/gateway/`), Docker build recipes, table generator scripts, benchmark harnesses, and documentation. **No model weights, importance matrices (`imatrix`), prebuilt vocabulary `.bin` tables, `.deb` packages, unmerged upstream PR diffs, prebuilt binaries, or third-party corpora are redistributed in this repository.**

---

## 1. Upstream Engine & Officially Merged PRs

### `ggml-org/llama.cpp` (MIT License)
- **Repository**: https://github.com/ggml-org/llama.cpp
- **Pinned Base Commit**: `0447d8f3f12628cf0277c253d0e3291a64922957` (`b13836`, 2026-12-30)
- **Officially Merged Upstream PRs included in `patches/0001-upstream-merged-prs.patch`** (both merged into `ggml-org/llama.cpp` under its MIT License):
  - **PR #36248** (`joelagnel`, merged): *server : wake the yield worker only when a task is queued* — https://github.com/ggml-org/llama.cpp/pull/36248
  - **PR #36316** (`0cc4m`, merged): *vulkan : use radix select for more TOP_K shapes* — https://github.com/ggml-org/llama.cpp/pull/36316

#### Verbatim MIT License Notice (`ggml-org/llama.cpp`)
```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Optional Upstream Open (Unmerged) PRs — Fetched at Build Time Only

To respect upstream authors and avoid redistributing unmerged work-in-progress diffs, the following two open upstream `ggml-org/llama.cpp` PRs are **NOT stored in `patches/`**. Instead, `docker/Dockerfile` fetches them directly from GitHub by pinned commit SHA and verifies their SHA-256 digest when `APPLY_UPSTREAM_OPEN_PRS=1` (opt out via `--build-arg APPLY_UPSTREAM_OPEN_PRS=0`):

- **PR #35994** (`nartovm`, open): *vulkan: skip empty columns in the scalar MUL_MAT_ID shaders*
  - Pull Request: https://github.com/ggml-org/llama.cpp/pull/35994
  - Pinned commit: `d12f7056ba90548c279876dd2d6ed788eb80b719`
- **PR #36116** (`Vim-01`, open): *vulkan : use 64x128 tile and BK_STEP=2 for cm1 int8 MMQ on AMD_RDNA3*
  - Pull Request: https://github.com/ggml-org/llama.cpp/pull/36116
  - Pinned commit: `90425cc0da1dceadc2607e3304257a18d4b2656d`

---

## 3. Upstream Issue Credited for Diagnosis

- **Issue #35291** (`MontyMcK`): *speculative : ngram drafters are not counted in need_n_rs_seq(), partial accepts on delta-net models take the checkpoint + replay path*
  - Issue: https://github.com/ggml-org/llama.cpp/issues/35291
  - The diagnosis is credited to `MontyMcK`; the `need_n_rs_seq()` fix in `patches/0004-optin-jp-guard-sampler.patch` (`common/common.h`) is an original implementation written for this project under MIT.

---

## 4. Referenced AI Models (Not Bundled)

- **`Qwen/Qwen4-35B-A3B`** (Alibaba Cloud / Qwen Team) — **Apache License 2.0**
  - https://huggingface.co/Qwen/Qwen4-35B-A3B
- **`unsloth/Qwen4-35B-A3B-GGUF`** (Unsloth) — **Apache License 2.0**
  - https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- **`satost112/Qwen4-35B-A3B-ja-clean`** & **`satost112/Qwen4-35B-A3B-ja-clean-GGUF`** (SkillBridge Inc.) — **Apache License 2.0**
  - https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF / https://github.com/skill-bridge/qwen4-ja-clean
- **`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`** (comparative evaluation only; not bundled) — **Apache License 2.0**
  - https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
- **`RadixArk/Qwen4-35B-A3B-Dflash2`** / **`incoai/Qwen4-35B-A3B-DFlash2`** (comparative evaluation only; not bundled) — **Apache License 2.0**

---

## 5. Opt-In XDNA 2 NPU Runtime & Decision Models (Not Bundled)

The optional [`npu/`](docs/npu-hybrid.md) sidecar is completely separate from the core `docker/` stack. No binaries, `.deb` packages, XRT libraries, or model weights are bundled in this repository.

### `ROCm/FastFlowLM` (`v1.0.18`, MIT License)
- **Repository**: https://github.com/ROCm/FastFlowLM
- **Build-Time Fetch Only**: `npu/Dockerfile.flm` downloads the official `fastflowlm_1.0.18_ubuntu26.04_amd64.deb` release directly from GitHub Releases and verifies its SHA-256 digest (`1e48b3e9afeb669571da2a1d2848b0b7a7165bdd5dbd8e8253b57cd2c4ad3559`). FastFlowLM's third-party component notices are distributed inside its upstream repository (`THIRD_PARTY_NOTICES.txt`).

#### Verbatim MIT License Notice (`ROCm/FastFlowLM`)
```text
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Provenance of `npu/gateway/`
- The gateway is an independent implementation, not a clean-room one: FastFlowLM's MIT-licensed source was read to confirm the HTTP field names and limits of `/v1/systemone`. No FastFlowLM code, comments, or prompts are copied.
- `sha256.hpp` is implemented from NIST FIPS 180-4. An earlier revision (commit `1c369c1`) closely resembled Brad Conte's public-domain [`crypto-algorithms`](https://github.com/B-Con/crypto-algorithms) in its buffering and padding; that code has been replaced.

### Host AMD XDNA / XRT Driver & Libraries (Host-Supplied, Not Bundled)
- `npu/compose.npu.yaml` bind-mounts the user's host-installed `libxrt-npu2` libraries read-only so `flm` matches the host `amdxdna` Linux kernel driver (`amd/xdna-driver`, `Xilinx/XRT`).

### Liquid AI `d1` Decision Models — **LFM Open License v1.0** (Not Bundled, Commercial Threshold Applies)
- **`LiquidAI/d1-2B`** (converted as **`FastFlowLM/D1-2B-NPU2`**) — **LFM Open License v1.0 (`lfm1.0`)**
  - Upstream: https://huggingface.co/LiquidAI/d1-2B
  - NPU2 conversion: https://huggingface.co/FastFlowLM/D1-2B-NPU2 (License text: https://huggingface.co/FastFlowLM/D1-2B-NPU2/blob/main/LICENSE)
- **`LiquidAI/d1-3B`** (converted as **`FastFlowLM/D1-3B-NPU2`**) — **LFM Open License v1.0 (`lfm1.0`)**
  - Upstream: https://huggingface.co/LiquidAI/d1-3B
  - NPU2 conversion: https://huggingface.co/FastFlowLM/D1-3B-NPU2 (License text: https://huggingface.co/FastFlowLM/D1-3B-NPU2/blob/main/LICENSE)
- **Important License Distinction:** Unlike the MIT / Apache-2.0 components in this repository, **LFM Open License v1.0** (Licensor: Liquid AI, Inc.) permits free use for research, non-commercial use, Qualified Non-Profit Organizations (for non-commercial or research purposes), and commercial entities whose annual revenue is **below $10,000,000 USD**. Commercial entities at or above the **$10,000,000 USD** annual revenue threshold must obtain a separate commercial license from Liquid AI, Inc. This repository's MIT-licensed C++17 gateway (`npu/gateway/`) only calls the HTTP `/v1/systemone` interface and bundles no model weights; users are responsible for reviewing and complying with `LICENSE` before downloading or deploying `d1:2b` or `d1:3b`.

---

## 6. Optional External Word Lists & Evaluation Corpora (Not Bundled)

- **Optional `--en-freq` word lists for `tools/gen_jp_guard_rules.py`**:
  - `google-10000-english` derives from the Google Web 1T 5-gram corpus (LDC); verify LDC license restrictions before commercial use.
  - `wordfreq` distributes code under Apache License 2.0 and frequency data under **CC-BY-SA-4.0**. Neither list is bundled; `tools/gen_jp_guard_rules.py` works without them by default.
- **Perplexity / KLD Evaluation Corpora**:
  - The reference 80K-token paired certification scores reported in `README.md` were measured locally against non-redistributed corpora (including a Japanese news dataset subject to CC BY-ND redistribution restrictions and local source trees).
  - External users reproducing perplexity/KLD gates should supply authorized public corpora directly (e.g., Japanese Wikipedia, Aozora Bunko, WikiText-2, and the `llama.cpp` source tree).
