# Opt-In XDNA 2 NPU Hybrid Tool-Output Pruning (`npu/`)

[← Back to README](../README.md) · Measured numbers: [benchmarks.md](benchmarks.md#4-optional-xdna-2-npu-hybrid-d12b--d13b--uma-contention) · Licenses: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#5-opt-in-xdna-2-npu-runtime--decision-models-not-bundled)

On Ryzen AI 9 HX 370, the integrated GPU (`87.00 GB/s` DDR5-5600) is bandwidth-bound during `Qwen4-35B-A3B` decoding, while the **50 TOPS AMD XDNA 2 NPU** (`/dev/accel/accel0`) sits idle. The optional `npu/` stack puts the NPU to work **before** `llama-server` prefill: a zero-dependency C++17 proxy (`npu/gateway/`) asks a local `ROCm/FastFlowLM` decision model (`d1:2b` or `d1:3b`) to score sections of long, noisy `role: "tool"` outputs and drop routine boilerplate while keeping the KV cache prefix byte-identical across turns.

> [!IMPORTANT]
> **Separate Model License (`LFM Open License v1.0`) — Read Before Commercial Use**
>
> - This repository's `npu/` C++ gateway and Docker recipes are **MIT-licensed**.
> - `ROCm/FastFlowLM v1.0.18` is **MIT-licensed** (fetched from GitHub Releases at build time with SHA-256 verification; not bundled).
> - **However, Liquid AI's `d1:2b` and `d1:3b` decision models (`FastFlowLM/D1-2B-NPU2`, `FastFlowLM/D1-3B-NPU2`) are distributed under the [LFM Open License v1.0](https://huggingface.co/FastFlowLM/D1-2B-NPU2/blob/main/LICENSE), NOT MIT or Apache-2.0.**
>   - Free for research, non-commercial use, Qualified Non-Profit Organizations (for non-commercial or research purposes), and commercial entities with annual revenue **below $10,000,000 USD**.
>   - Commercial entities with annual revenue of **$10,000,000 USD or more** require a separate commercial license from Liquid AI, Inc.
> - No `d1` weights are bundled in this repository; they are downloaded by `flm` only if you explicitly start `npu/compose.npu.yaml`. The core Apache-2.0 / MIT `docker/` stack has zero dependency on `npu/`.

> [!WARNING]
> **Lossy Compression & High-Stakes Safety Notice**
>
> - **Pre-prefill pruning is lossy.** Even with header/tail retention, deterministic fatal-marker preservation, template-frequency outlier isolation, and contrast-gated relative-peak rescue, low-signal lines can still be dropped (`1/50` required-span drops on `d1:2b` v2.1; `0/50` on `d1:3b` v2).
> - **Do not enable blindly on high-stakes workflows** such as safety-critical operations, medical/legal/compliance review, security audits, financial reconciliation, or exact diff verification where omitting a single unobvious line could cause silent failure or wrong actions. For sensitive turns, connect directly to `:8080`, pass `X-NPU-Prune: 0`, or use `d1:3b` with manual verification.
> - **Scope of speedup:** Pruning speeds up agent turns with long, noisy tool outputs (`1.584×` on an 18-case synthetic suite; `1.867×` on a 5-turn KV suite). It does **not** speed up raw single-turn chat decoding or short prompts (tool outputs `< 600` chars bypass the NPU with `0 ms` overhead). All NPU numbers were measured on local synthetic agent suites rather than external benchmarks such as SWE-bench; the suites are not included in this repository.

---

## Architecture & Design Rules

1. **Sequential Execution Only (`NPU → iGPU`, never `NPU // iGPU`)**:
   - Because the XDNA 2 NPU and Radeon 890M share the same 64 GiB DDR5-5600 UMA pool, running them **concurrently** collapses `Qwen4` decode by **−46%** and 10K prefill by **−35%** (while the NPU slows only `+5.5%`).
   - Running **sequentially** via the gateway (NPU completes pruning before forwarding to `llama-server`) introduces **zero measurable impact** (`no diff`, `n=5`) on `Qwen4`. Do not run unrelated NPU jobs while `Qwen4` is actively decoding.
2. **Pre-Prefill Immutable KV Cache Protection**:
   - Post-hoc history compaction invalidates `llama-server`'s KV prefix (`min_reuse = 0.4367`, **`+26.7%` slower** than no pruning). Re-pruning without caching also breaks prefix reuse (`+7.9%` slower).
   - `npu_hybrid_gateway` prunes each `role: "tool"` message **once** before its first prefill and pins the resulting string (including raw pass-through on NPU timeout/error) in an **immutable in-memory LRU cache** keyed by `(session_id, tool_call_id, sha256(raw))`. Every subsequent turn receives byte-identical history (`min_reuse = 1.0035`, `0.0 ms` NPU overhead on cache hits).
3. **Structure-Aware Segmentation & JSON Tool Envelopes**:
   - **Template-frequency outlier isolation (`pruner.hpp`)**: Collapses variable numbers/hex runs to detect repetitive bulk lines (`>= 40%` repetitive), isolates rare lines (`±1` neighbor context) into dedicated spans so a single anomaly is not diluted by boilerplate, and scores up to 16 uncertain spans in **one** `POST /v1/systemone` forward pass.
   - **Contrast-gated relative-peak rescue (`d1:2b` v2.1)**: Rescues top-2 uncertain spans whose probability exceeds `1.65 × median_p` (zero rescue on flat noise), cutting `d1:2b` required-span drops from `5/50` to `1/50` (`0/17` Japanese) while preserving `69.0%` noise reduction.
   - **JSON envelope unwrapping**: Automatically unwraps single-line JSON tool results (such as `{"content":"...\n..."}`, `{"output":"...\n...","exit_code":0}`, or `{"results":[{"content":"...\n..."}]}`), prunes the unescaped multiline payload fields, and re-serializes valid JSON with all metadata intact. Also supports multi-part `role: "tool"` arrays (`[{"type":"text","text":"..."}]`).
   - **Fail-open**: If `flm` is down, returns non-200, or exceeds `--npu-timeout-ms` (default `10000` ms), the gateway forwards the original raw payload unchanged and pins it in the cache so subsequent turns stay KV-compatible.

---

## Mode Selection (`d1:2b` vs `d1:3b`)

| Mode | Model (`FLM_DECISION_MODEL`) | Gateway Flags | Co-Resident RAM (`MemAvail`) | 50-Case Drops (`fk=1` / `fk=0`) | `adv10` Zero-Keyword Drops | NPU Median | 18-Case Synthetic ABBA E2E |
|---|---|---|---:|---:|---:|---:|---:|
| **Default (Fast)** | `d1:2b` (`v1.0.18`) | `th=0.15, rp=2/1.65` | `2.00 GiB` (`16.72 GiB`) | `1/50` / `1/50` (`0/17` JP) | `1/10` (`0/5` JP) | `1,152 ms` (`6,091 t/s`) | **`1.584×`** (`284.3s → 179.5s`) |
| **High-Recall** | `d1:3b` (`v1.0.18`) | `th=0.25, rp=0` *(or `th=0.15`)* | `2.92 GiB` (`16.85 GiB`) | **`0/50`** (`th=0.15 fk=0: 0/50`) | `1/10` (`th=0.15: 0/10`) | `2,744 ms` (`2,545 t/s`) | **`1.334×`** (`285.1s → 213.6s`) |

---

## Quickstart

### Prerequisites

- Core `qwen4` server running on `http://127.0.0.1:8080` (from [`docker/compose.yaml`](../docker/compose.yaml)).
- AMD Ryzen AI XDNA 2 NPU (`/dev/accel/accel0`), Linux `amdxdna` kernel driver, and host XRT runtime libraries (`libxrt-npu2` under `/usr/lib/x86_64-linux-gnu/`).
- Confirm you satisfy the **LFM Open License v1.0** terms before downloading `d1:2b` or `d1:3b`.

### Build and Start

From the repository root:

```bash
mkdir -p npu/flm-cache

RENDER_GID=$(getent group render | cut -d: -f3) \
XRT_VER=$(basename "$(ls /usr/lib/x86_64-linux-gnu/libxrt_core.so.2.* | head -n1)" | sed 's/libxrt_core\.so\.//') \
  docker compose -f npu/compose.npu.yaml up -d --build

curl -sf http://127.0.0.1:52625/v1/systemone/models
curl -sf http://127.0.0.1:8081/gateway/health
```

Switch to `d1:3b` (high-recall mode):

```bash
FLM_DECISION_MODEL=d1:3b PRUNE_THRESHOLD=0.25 REL_PEAK_TOPK=0 \
RENDER_GID=$(getent group render | cut -d: -f3) \
XRT_VER=$(basename "$(ls /usr/lib/x86_64-linux-gnu/libxrt_core.so.2.* | head -n1)" | sed 's/libxrt_core\.so\.//') \
  docker compose -f npu/compose.npu.yaml up -d --force-recreate
```

Stop and remove the optional sidecar (leaves `:8080` untouched):

```bash
docker compose -f npu/compose.npu.yaml down
```

### Client Usage & Headers

Point any OpenAI-compatible client at `http://127.0.0.1:8081/v1` and pass a stable per-conversation session ID in `X-Session-Id` (or `X-NPU-Session-Id`) so multi-turn KV caching stays isolated per session:

| Header / Endpoint | Purpose |
|---|---|
| `X-Session-Id: <id>` | Scopes the immutable prune cache per conversation (prevents cross-session cache mixing). |
| `X-NPU-Prune: 0\|1` | Per-request bypass (`0`) or enable (`1`) for A/B testing or sensitive turns. |
| `X-NPU-Debug: 1` | Adds `X-NPU-Ms`, `X-NPU-Raw-Chars`, `X-NPU-Pruned-Chars`, `X-NPU-Cache-Hit`, `X-NPU-Fallback` response headers. |
| `X-NPU-Prune-Threshold: <float>` | Per-request threshold override (e.g. `0.15` or `0.25`). |
| `X-NPU-Force-Keep: 0\|1` | Toggle deterministic fatal-marker force-keep (`0` = pure NPU scoring). |
| `GET /gateway/health` / `GET /gateway/stats` | Health check and live pruning / cache / fallback counters. |
| `POST /gateway/prune` | Direct standalone pruning test endpoint (`{"state","query","session_id","tool_call_id"}`). |

### Running C++ Unit Tests Locally

```bash
make -C npu/gateway clean all test
```

---

## Security Warnings

1. **No Authentication or TLS:** Neither `flm` (`:52625`) nor `npu-hybrid-gateway` (`:8081`) provides built-in authentication or TLS. Both refuse or avoid non-loopback exposure by default (`npu_hybrid_gateway` refuses non-loopback binds unless `--allow-non-loopback` is explicitly set). Keep both bound to `127.0.0.1` unless placed behind an authenticated TLS reverse proxy.
2. **Least-Privilege NPU Access:** Pass only `/dev/accel/accel0`, the host `render` GID, `IPC_LOCK`, and `memlock=-1`. Never enable `--privileged`.
3. **In-Memory Cache Scope:** Pruned tool outputs are held in RAM (default max 128 MiB / 4,096 entries, cleared on restart). Multi-user callers must supply distinct, unguessable `X-Session-Id` values or run single-user only.
