#!/usr/bin/env bash
set -euo pipefail

export WANDB_MODE="${WANDB_MODE:-offline}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

TRAIN_CONFIG="./configs/train/reasoning.yaml" ##

# Use the training configuration name as the Weights & Biases project name.
TRAIN_NAME="$(basename "$TRAIN_CONFIG" .yaml)" ##
export WANDB_PROJECT="$TRAIN_NAME" ##
export WANDB_ENTITY="${WANDB_ENTITY:-}" ##

# Resolve repository paths and switch to the SFT framework root.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SFT_ROOT="${REPO_ROOT}/train/sft/LLaMA-Factory"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" # Make repository modules importable.
export PYTHONPATH="${SFT_ROOT}:${PYTHONPATH}" # Make LLaMA-Factory importable.
cd "${SFT_ROOT}"

# Record the training log.
mkdir -p ./log
LOG_FILE="./log/train_${TRAIN_NAME}_$TIMESTAMP.log"

## Train multimodal reasoning.
llamafactory-cli train "$TRAIN_CONFIG" \
    model_name_or_path="${BASE_MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}" \
    output_dir="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/checkpoints}/sft/reasoning/stage1/${TRAIN_NAME}/${TIMESTAMP}" \
    2>&1 | tee "${LOG_FILE}"
