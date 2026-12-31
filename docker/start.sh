#!/bin/sh
# Qwen4-35B-A3B container entrypoint for Ryzen AI 9 HX 370 / Radeon 890M (gfx1150).
# Opt-in jp-guard is disabled by default (JP_GUARD=0).
set -eu
set -f

set -- /app/llama-server \
  -m "${MODEL_PATH:-/models/Qwen4-35B-A3B-ja-clean-Q4_K_M.gguf}" \
  --alias qwen4-35b-a3b --host 0.0.0.0 --port 8080 \
  -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max "${SPEC_NMAX:-2}" --spec-draft-p-min "${SPEC_PMIN:-0.50}" \
  -c 262144 -cms 1024 -ctxcp 64 -cram 4096 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -ub "${UBATCH:-4096}" -b "${BATCH:-4096}" \
  -t "${THREADS:-4}" --cpu-range "${CPU_RANGE:-0-3}" \
  -tb "${THREADS_BATCH:-12}" --cpu-range-batch "${CPU_RANGE_BATCH:-0-11}" \
  --poll 0 -np 1 --jinja --metrics \
  --act-type "${ACT_TYPE:-bf16}" \
  --temp 0.7 --top-p 0.90 --top-k 20 --min-p 0.05 --presence-penalty 0.0 \
  --reasoning-format deepseek --reasoning-budget 2048 \
  --cache-disk "${CACHE_DISK_DIR:-/cache-disk}" \
  --cache-disk-max-size "${CACHE_DISK_MAX_MB:-16384}"

if [ "${JP_GUARD:-0}" = "1" ]; then
  set -- "$@" --jp-guard-rules "${JP_GUARD_RULES:-/config/jp_guard_v1.bin}" --jp-guard-think-en-scale 0.0
fi

exec "$@"
