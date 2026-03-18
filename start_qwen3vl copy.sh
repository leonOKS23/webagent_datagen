#!/usr/bin/env bash
set -e

source ~/venvs/vllm/bin/activate

# Use GPU1 (adjust if necessary)
export CUDA_VISIBLE_DEVICES=7

exec vllm serve Qwen/Qwen3-VL-4B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --dtype auto \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.60 \
  --max-num-seqs 2

