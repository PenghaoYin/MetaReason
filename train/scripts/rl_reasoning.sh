#!/usr/bin/env bash
#
# This launcher supports multi-GPU training on a single node.
set -euo pipefail
# set -x
export TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# Default log rotation: three 50 MB files, checked every 30 seconds.
RL_LOG_MAX_MB="${RL_LOG_MAX_MB:-50}"
RL_LOG_BACKUP_COUNT="${RL_LOG_BACKUP_COUNT:-3}"
RL_LOG_ROTATE_INTERVAL_SEC="${RL_LOG_ROTATE_INTERVAL_SEC:-30}"
LOGROTATE_BIN="${LOGROTATE_BIN:-/usr/sbin/logrotate}"

LOGROTATE_CONF=""
LOGROTATE_STATE=""
LOGROTATE_PID=""

setup_log_rotation() {
    if [[ ! -x "${LOGROTATE_BIN}" ]]; then
        LOGROTATE_BIN="$(command -v logrotate || true)"
    fi

    if [[ -z "${LOGROTATE_BIN}" || ! -x "${LOGROTATE_BIN}" ]]; then
        echo "Warning: logrotate not found, log rotation disabled for ${LOG_FILE}" >&2
        return 0
    fi

    LOGROTATE_CONF="/tmp/rl_logrotate_${TIMESTAMP}_$$.conf"
    LOGROTATE_STATE="/tmp/rl_logrotate_${TIMESTAMP}_$$.state"

    cat > "${LOGROTATE_CONF}" <<EOF
${LOG_FILE} {
    size ${RL_LOG_MAX_MB}M
    rotate ${RL_LOG_BACKUP_COUNT}
    copytruncate
    missingok
    notifempty
}
EOF

    (
        while true; do
            if ! "${LOGROTATE_BIN}" -s "${LOGROTATE_STATE}" "${LOGROTATE_CONF}"; then
                echo "Error: logrotate failed for ${LOG_FILE}" >&2
            fi
            sleep "${RL_LOG_ROTATE_INTERVAL_SEC}"
        done
    ) &
    LOGROTATE_PID=$!
}

cleanup_log_rotation() {
    if [[ -n "${LOGROTATE_PID}" ]]; then
        kill "${LOGROTATE_PID}" >/dev/null 2>&1 || true
        wait "${LOGROTATE_PID}" 2>/dev/null || true
    fi
    [[ -n "${LOGROTATE_CONF}" ]] && rm -f "${LOGROTATE_CONF}" >/dev/null 2>&1 || true
    [[ -n "${LOGROTATE_STATE}" ]] && rm -f "${LOGROTATE_STATE}" >/dev/null 2>&1 || true
}
trap cleanup_log_rotation EXIT INT TERM

# Configure the runtime environment.
export REWARD_MODEL_BASE_URL="${REWARD_MODEL_BASE_URL:-http://127.0.0.1:23334/v1}"

# Resolve repository paths and switch to the RL framework root.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RL_ROOT="${REPO_ROOT}/train/rl/verl-tool"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" # Make repository modules importable.
export PYTHONPATH="${RL_ROOT}:${PYTHONPATH}"
cd "${RL_ROOT}"

# Start training.
mkdir -p ./logs
LOG_FILE="$(pwd)/logs/RL_${TIMESTAMP}.log"
setup_log_rotation
bash custom_scripts/geometry_single_node.sh 2>&1 | tee "${LOG_FILE}"
