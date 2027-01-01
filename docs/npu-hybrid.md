# Tool-Output Gateway and Optional XDNA 2 NPU (`npu/`)

[← Back to README](../README.md) · Measured numbers: [benchmarks.md](benchmarks.md#5-tool-output-gateway-v32) · Licenses: [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#5-opt-in-xdna-2-npu-runtime--decision-models-not-bundled)

Coding agents send long tool outputs to the model: logs, search results, web pages. Reading them takes most of the time on an integrated GPU. The gateway is a small C++17 proxy that sits in front of `llama-server` and shortens those outputs before the model reads them.

- **By default it uses rules only.** No NPU, no extra model, and no extra license. On 12 synthetic agent tasks it cut the total time from 1,002 s to 675 s (`1.48×`).
- **The NPU is optional.** It can score tool outputs, as in `v31`, or watch the model's reasoning. Scoring on the NPU was slower than the rules in our tests, so it is no longer the default.

> [!WARNING]
> **Shortening can hide details.**
>
> - Each cut leaves a one-line note with the path of the full text, but the model has to notice that it needs it and read the file.
> - Do not use the gateway for safety-critical, medical, legal, or compliance work, security audits, financial reconciliation, or exact diff checks. Send `X-NPU-Prune: 0`, or connect directly to `:8080`.
> - It does not speed up ordinary chat or short prompts.

> [!IMPORTANT]
> **The gateway stores full tool outputs on disk.** They are plain text in `~/.local/state/npu-gateway/tool-out/`, readable only by your user, and deleted after 14 days. They can contain anything your tools print, including secrets and personal data. See [Stored data](#stored-data).

## Changes from v31

| | `v31` | `v32` |
|---|---|---|
| `docker compose up` starts | Gateway and FastFlowLM | Gateway only; add `--profile npu` for FastFlowLM |
| Default shortening | NPU scoring | Rules |
| Removed text | Lost | Kept on disk and referenced in the output |
| `read_file` outputs | Shortened | Never shortened by the rules |

To keep the `v31` behavior, use `GATEWAY_ARM=C` with `--profile npu`.

## Quickstart (rules only)

You need the core server from [`docker/compose.yaml`](../docker/compose.yaml) running on `http://127.0.0.1:8080`. From the repository root:

```bash
mkdir -p -m 700 "$HOME/.local/state/npu-gateway"

GATEWAY_UID=$(id -u) GATEWAY_GID=$(id -g) \
  docker compose -f npu/compose.npu.yaml up -d --build

curl -sf http://127.0.0.1:8081/gateway/health
```

Create the directory first. If Docker creates it, it belongs to root, and the gateway then forwards every tool output in full because it cannot store a copy.

Point your client at `http://127.0.0.1:8081/v1` and send a stable ID per conversation in `X-Session-Id`. Two more things matter for agents:

- **The agent needs a file-reading tool** that accepts a path, a start line, and a line count, and it must be able to read the state directory. An agent in a container needs that directory mounted at the same path.
- **The notes are in Japanese**, for example `[省略 120 行: 31-150 行目。… 不足時のみ全文: <path> を offset=31 limit=120 で読めます]` ("120 lines omitted … read the full text at …"). Qwen4 followed them in both Japanese and English tasks.

Stop it with `docker compose -f npu/compose.npu.yaml down`. The core server keeps running.

## How the rules work

1. **Keep a full copy.** Before anything is cut, the full text is written to the state directory. If that fails, the output is forwarded unchanged.
2. **Cut repetitive lines.** Outputs of about 800 tokens or more are split into sections. The gateway keeps the beginning, the end, error lines, lines that break the pattern around them, and lines that share rare words with the model's last reasoning, its tool call, or your question.
3. **Back off when it does not help.** If the model runs the same command three times in a row, the third output is sent in full. After the model has gone back to stored text more than 6 times in a conversation, the gateway stops cutting.

`read_file` outputs and instruction/schema tools (`skill_view`, `tool_describe`, `skills_list`, `skill_manage`) are never shortened across any mode (`B`, `C`, or `D`). External untrusted-output wrappers (`<untrusted_tool_result ...>...</untrusted_tool_result>`) are preserved verbatim around shortened payloads. Nested JSON tool results — including long single-line page extracts (such as `{"results":[{"content":"..."}]}`) and JSON object arrays of 6 or more items (such as `{"data":{"web":[...]}}`) — stay valid JSON. Each shortened field or array gets its own stored file wrapped to at most 1,800 Unicode codepoints per line so that clients with a 2,000-character per-line read limit can inspect omitted ranges without mid-line truncation, and the 1-based line numbers in the notes match the stored file exactly.

**Past turns never change.** Each tool output is shortened once, before the model first reads it, and the result is kept in memory. Later turns send the same bytes, so `llama-server` can reuse its cache. Rewriting history afterwards was 26.7% slower than not shortening at all ([measurements](benchmarks.md#42-5-turn-kv-prefix-preservation-10k-system--4-tool-turns-cold-npu-included)).

### Optional: line diffs for repeated commands

When a command runs again with the same arguments, the gateway can send only the changed lines. This is off by default: it is very fast, but **the model sometimes misreads a diff**, for example by leaving out a test that was failing before and still fails ([tests](benchmarks.md#53-repeated-command-as-a-diff)).

To try it, start the gateway with `GATEWAY_ARM=D` (its default stages are `t1,t2,rules`). A diff is used only if at most 40% of the output changed, the earlier output was sent in full and is still in the conversation word for word, and the request does not turn reasoning off (`reasoning_budget_tokens: 0`, `thinking_budget_tokens: 0`, `chat_template_kwargs.enable_thinking: false`, or `reasoning_effort: "none"|"off"`).

## Optional: use the NPU

> [!IMPORTANT]
> **The decision models have their own license.** The gateway and FastFlowLM v1.0.18 are MIT. Liquid AI's `d1:2b` and `d1:3b` models are under the [LFM Open License v1.0](https://huggingface.co/FastFlowLM/D1-2B-NPU2/blob/main/LICENSE).
>
> - Free for research, non-commercial use, Qualified Non-Profit Organizations (for non-commercial or research purposes), and commercial entities whose annual gross revenue — aggregated across parent, subsidiary, and affiliated entities under 50%+ common control — is below **$10,000,000 USD**.
> - Commercial entities at or above that aggregate revenue need a separate license from Liquid AI, Inc.
> - No weights are in this repository. FastFlowLM downloads them only when you start the `npu` profile.
> - Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT License).

You also need an XDNA 2 NPU (`/dev/accel/accel0`), the `amdxdna` kernel driver, and the host XRT libraries (`libxrt-npu2` under `/usr/lib/x86_64-linux-gnu/`).

```bash
mkdir -p npu/flm-cache
export GATEWAY_UID=$(id -u) GATEWAY_GID=$(id -g)
export RENDER_GID=$(getent group render | cut -d: -f3)
export XRT_VER=$(basename "$(ls /usr/lib/x86_64-linux-gnu/libxrt_core.so.2.* | head -n1)" | sed 's/libxrt_core\.so\.//')

# Rules for tool outputs, plus the reasoning watcher in log-only mode
WATCH_MODE=shadow docker compose -f npu/compose.npu.yaml --profile npu up -d --build

# Or: score tool outputs on the NPU, as in v31
GATEWAY_ARM=C docker compose -f npu/compose.npu.yaml --profile npu up -d --build

curl -sf http://127.0.0.1:52625/v1/systemone/models
```

### Reasoning watcher (experimental)

Sometimes the model keeps reasoning after it has settled on an answer. Every 256 reasoning tokens, the watcher asks `d1:2b` whether the answer is already settled. When the evidence adds up, it can tell `llama-server` to end the reasoning and write the answer.

| `WATCH_MODE` | Effect |
|---|---|
| `off` (default) | No watching |
| `shadow` | Logs when it would have stopped. The output does not change |
| `active` | Ends the reasoning |

**Stay on `shadow` unless you are testing.** The evidence for `active` is thin: on 16 hard problems it fired once, and the median time changed by 1%. In a 51-point offline cutoff replay on those same traces, single-step thresholds peaked at `8/9` (`88.9%`) agreement and turned net slower at `p >= 0.60` when post-stop re-derivation offset saved reasoning tokens. We set a bar of 200 logged cases with at least 97% agreement before turning it on, and have 2 so far. [Full results](benchmarks.md#54-reasoning-watcher).

In `active` mode only, `--watch-end-message` (`WATCH_END_MESSAGE`, default `none`) can optionally send a `reasoning_budget_message` closing instruction (`auto` selects a short Japanese or English instruction, or pass custom text; never overwrites a client-supplied message and is never injected in `shadow` or `off`). It is off by default because paired tests showed mixed wall-time effects on English prompts and no change on Japanese prompts when `llama-server` runs with `--jp-guard-rules` (which supplies its own Japanese closing message).

The watcher skips requests that define `tools`, which includes most agent traffic, unless the gateway runs with `--watch-allow-tools 1`. It also skips non-streaming requests that ask for log probabilities or several choices.

### Scoring tool outputs on the NPU

| Model | Settings | Extra memory | Required details dropped (50 cases) | Median NPU time | 18-case speedup |
|---|---|---:|---:|---:|---:|
| `d1:2b` (default) | `PRUNE_THRESHOLD=0.15 REL_PEAK_TOPK=2` | 2.00 GiB | 1 | 1,152 ms | `1.584×` |
| `d1:3b` | `FLM_DECISION_MODEL=d1:3b PRUNE_THRESHOLD=0.25 REL_PEAK_TOPK=0` | 2.92 GiB | 0 | 2,744 ms | `1.334×` |

These are `v31` measurements with `GATEWAY_ARM=C`. This mode leaves no path to the full text. If the NPU fails or takes longer than 10 seconds, the output is forwarded unchanged.

**Do not run other NPU jobs while the model is writing.** The NPU and GPU share memory, and running both at full load cut decode speed by about 46%. Scoring runs before the model starts, so it does not have this problem. The watcher runs during decoding, but only for about 0.2 s every 256 tokens; median decode speed did not drop in our 16-problem test.

## Reference

### Modes

Set the default with `GATEWAY_ARM`, or choose per request with `X-NPU-Arm`.

| Mode | What it does |
|---|---|
| `A` | Forwards everything unchanged |
| `B` (default) | Rules |
| `C` | NPU scoring, as in `v31` |
| `D` | Your choice of stages, for experiments: `GATEWAY_STAGES` or `X-NPU-Stages` with `t0` (log), `t1` (diff), `t2` (cut and reference), `t3` (match terms), `t4` (calibrated thresholds), `rules`, `t5_shadow`, `t5_active` |

### Headers and endpoints

| Header or endpoint | Purpose |
|---|---|
| `X-Session-Id: <id>` | Keeps conversations apart. `X-NPU-Session-Id` also works |
| `X-NPU-Prune: 0` | Forwards this request unchanged |
| `X-NPU-Arm: A\|B\|C\|D` | Mode for this request |
| `X-NPU-Watch: off\|shadow\|active` | Watcher mode for this request |
| `X-NPU-Watch-End-Message: none\|auto\|<text>` | Optional `reasoning_budget_message` for `active` watch mode (default `none`) |
| `X-NPU-Debug: 1` | Adds response headers such as `X-NPU-Raw-Chars`, `X-NPU-Pruned-Chars`, `X-NPU-Calls`, and `X-NPU-Stubs` |
| `X-NPU-Prune-Threshold: <float>` | NPU score threshold for this request (modes `C` and `D`) |
| `GET /gateway/health`, `GET /gateway/stats` | Health check and counters |
| `POST /gateway/prune` | Shortens one text without calling the model: `{"state","query","session_id","tool_call_id"}` |

### Compose variables

| Variable | Default | Purpose |
|---|---|---|
| `STATE_DIR` | `~/.local/state/npu-gateway` | Where full outputs and logs are stored |
| `RETENTION_DAYS` | `14` | Days to keep full outputs |
| `TELEMETRY` | `0` | `1` logs each shortening decision |
| `WATCH_END_MESSAGE` | `none` | Optional `reasoning_budget_message` (`none`, `auto`, or text; `WATCH_MODE=active` only) |
| `GATEWAY_PORT`, `LLM_PORT` | `8081`, `8080` | Ports on `127.0.0.1` |

### Stored data

| File in `STATE_DIR` | Written when | Contains | Deleted |
|---|---|---|---|
| `tool-out/<session>/*.txt` | Modes `B` and `D` | Full tool outputs | After `RETENTION_DAYS`, checked at startup and every 6 hours while in use |
| `telemetry.jsonl` | `TELEMETRY=1` or stage `t0` | Tool arguments and the last 200 characters of reasoning | Never; delete it yourself |
| `watch.jsonl` | Watcher on | Scores and the last 200 characters of reasoning | Never; delete it yourself |

Nothing is sent anywhere except to `llama-server` and, if enabled, the local FastFlowLM server. To erase everything, stop the gateway and delete the directory.

### Tests

```bash
make -C npu/gateway clean all test
```

## Security

1. **No authentication or TLS.** Keep `flm` (`:52625`) and the gateway (`:8081`) on `127.0.0.1`, or put them behind an authenticated TLS proxy. The gateway refuses other addresses unless you pass `--allow-non-loopback`.
2. **Single user.** Everyone who can reach the gateway shares its memory, its stored files, and, without `X-Session-Id`, one session.
3. **Least privilege.** The gateway container runs as your user with no capabilities. FastFlowLM needs only `/dev/accel/accel0`, the `render` group, `IPC_LOCK`, and `memlock=-1`. Never use `--privileged`.

## Credits

The rules build on published ideas: the Myers diff algorithm, pruning context by what the agent is looking for (SWE-Pruner), and keeping the prompt cache intact. The check that an earlier output is still in the conversation comes from a bug report by `xlionjuan`. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#7-ideas-and-references) for the full list.
