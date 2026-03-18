#!/usr/bin/env bash
# Qwen3.5-397B-A17B on vLLM.
#
# This checkpoint is huge: 1–2×48GB will OOM. Use TP_SIZE=8 on 8 GPUs if you have them.
#   nohup env TP_SIZE=8 VLLM_PORT=8001 bash start_qwen35_vllm.sh > vllm_qwen35.log 2>&1 &
#
# If Exit 126: use `bash start_qwen35_vllm.sh`. Fix CRLF: sed -i 's/\r$//' start_qwen35_vllm.sh
# Optional: LANGUAGE_MODEL_ONLY=1 adds --language-model-only (saves vision RAM, not MoE size).

set -euo pipefail

VLLM_PORT="${VLLM_PORT:-8000}"

TP_SIZE="${TP_SIZE:-1}"
if ! [[ "${TP_SIZE}" =~ ^[1-8]$ ]]; then
  echo "TP_SIZE must be 1–8 (got: ${TP_SIZE})" >&2
  exit 1
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  devs=()
  for ((i = 0; i < TP_SIZE; i++)); do
    devs+=("$i")
  done
  export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${devs[*]}")"
fi

if [[ -f "${HOME}/venvs/vllm/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/venvs/vllm/bin/activate"
fi

EXTRA=()
if [[ "${LANGUAGE_MODEL_ONLY:-0}" == "1" ]]; then
  EXTRA+=(--language-model-only)
fi

exec vllm serve Qwen/Qwen3.5-397B-A17B \
  --host 0.0.0.0 \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN:-65536}" \
  --reasoning-parser qwen3 \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}" \
  --max-num-seqs "${MAX_NUM_SEQS:-2}" \
  "${EXTRA[@]}"
