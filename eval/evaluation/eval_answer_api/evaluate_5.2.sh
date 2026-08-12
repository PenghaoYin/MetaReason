#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFERENCE_DIR="${1:?Usage: $0 INFERENCE_DIR}"

: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before running the evaluator.}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
EVAL_MAX_WORKERS="${EVAL_MAX_WORKERS:-32}"
EVAL_MAX_TOKENS="${EVAL_MAX_TOKENS:-4096}"
EVAL_REASONING_EFFORT="${EVAL_REASONING_EFFORT:-low}"

python "${SCRIPT_DIR}/evaluate.py" \
    --inference_dir "${INFERENCE_DIR}" \
    --model "${JUDGE_MODEL:-gpt-5.2}" \
    --api_key "$OPENAI_API_KEY" \
    --base_url "$OPENAI_BASE_URL" \
    --max_workers "$EVAL_MAX_WORKERS" \
    --temperature 0.0 \
    --max_tokens "$EVAL_MAX_TOKENS" \
    --reasoning_effort "$EVAL_REASONING_EFFORT"
