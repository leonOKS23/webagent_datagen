#!/usr/bin/env bash
# Qwen3.5-35B-A3B on vLLM — https://huggingface.co/Qwen/Qwen3.5-35B-A3B
#
# Official example uses TP=8 + max-model-len 262144. Start smaller if you OOM:
#   TP_SIZE=2 MAX_MODEL_LEN=65536 bash start_qwen35_35b_vllm.sh
#
# nohup examples:
#   nohup env CUDA_VISIBLE_DEVICES=0,1 TP_SIZE=2 VLLM_PORT=8001 bash start_qwen35_35b_vllm.sh > vllm_qwen35_35b.log 2>&1 &
#   nohup env TP_SIZE=8 VLLM_PORT=8001 bash start_qwen35_35b_vllm.sh > vllm_qwen35_35b.log 2>&1 &
#
# LANGUAGE_MODEL_ONLY=1  → text-only (more KV headroom). TOOL_USE=1 → tool calling.

set -euo pipefail

VLLM_PORT="${VLLM_PORT:-8000}"
MODEL="${MODEL:-Qwen/Qwen3.5-35B-A3B}"

TP_SIZE="${TP_SIZE:-2}"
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
if [[ "${TOOL_USE:-0}" == "1" ]]; then
  EXTRA+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder)
fi

exec vllm serve "${MODEL}" \
  --host 0.0.0.0 \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN:-131072}" \
  --reasoning-parser qwen3 \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}" \
  --max-num-seqs "${MAX_NUM_SEQS:-4}" \
  "${EXTRA[@]}"
