#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-MetaReason-RL}" ## MetaReason-Geo-SFT Qwen3VL-8B-SFT-textonly gemini-3.1-pro-preview
BENCHMARK_NAME="${BENCHMARK_NAME:-GeoLaux_mini_en}" ##
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_WORKERS="${MAX_WORKERS:-32}"
MAX_ITERATIONS="${MAX_ITERATIONS:-10}"
TEMPERATURE="${TEMPERATURE:-0.0}"
N_GPUS=8 # Number of visible GPUs; used to derive CUDA_VISIBLE_DEVICES below.
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((N_GPUS - 1)))
SEED="${SEED:-42}"
SAVE_DIR="${SAVE_DIR:-./eval/inference/outputs}"

echo "Evaluating model ${MODEL_NAME} on benchmark ${BENCHMARK_NAME}. Confirm that the model is compatible with the inference environment."

# Resolve the script directory and repository root.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Make repository modules importable.
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Configure the output log.
LOG_DIR="${SCRIPT_DIR}/log"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/inference_$(date +'%Y%m%d_%H%M%S').log"

python -u eval/inference/inference.py \
  --model_name "${MODEL_NAME}" \
  --benchmark_name "${BENCHMARK_NAME}" \
  --batch_size "${BATCH_SIZE}" \
  --max_workers "${MAX_WORKERS}" \
  --max_iterations "${MAX_ITERATIONS}" \
  --temperature "${TEMPERATURE}" \
  --save_dir "${SAVE_DIR}" \
  --seed "${SEED}" \
  2>&1 | tee -a "${LOG_FILE}"
