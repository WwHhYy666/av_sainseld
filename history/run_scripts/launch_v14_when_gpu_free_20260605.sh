#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"

GPU_LIST="${GPU_LIST:-6,7,5}"
MAX_USED_MB="${MAX_USED_MB:-6000}"
MAX_UTIL="${MAX_UTIL:-20}"
POLL_SECONDS="${POLL_SECONDS:-60}"
LOG_PATH="${LOG_PATH:-${ROOT}/experiments/formal_v14_weakclass_expert_waiter_20260605.log}"

log() {
  echo "$*" >> "${LOG_PATH}"
}

log "[V14-WAIT] START $(date '+%F %T')"
log "[V14-WAIT] gpu_list=${GPU_LIST} max_used_mb=${MAX_USED_MB} max_util=${MAX_UTIL} poll=${POLL_SECONDS}s"

while true; do
  gpu_status="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>&1)" || {
    log "[V14-WAIT] $(date '+%F %T') nvidia-smi failed: ${gpu_status}"
    sleep "${POLL_SECONDS}"
    continue
  }
  log "[V14-WAIT] $(date '+%F %T') status: ${gpu_status//$'\n'/ | }"
  while IFS=, read -r idx used util; do
    idx="$(echo "${idx}" | xargs)"
    used="$(echo "${used}" | xargs)"
    util="$(echo "${util}" | xargs)"
    IFS=',' read -ra wanted <<< "${GPU_LIST}"
    for gpu in "${wanted[@]}"; do
      gpu="$(echo "${gpu}" | xargs)"
      if [[ "${idx}" == "${gpu}" && "${used}" -le "${MAX_USED_MB}" && "${util}" -le "${MAX_UTIL}" ]]; then
        log "[V14-WAIT] $(date '+%F %T') launching on GPU ${idx} (used=${used}MB util=${util}%)"
        export CUDA_VISIBLE_DEVICES="${idx}"
        exec "${ROOT}/history/run_scripts/launch_v14_weakclass_expert_20260605.sh" >> "${LOG_PATH}" 2>&1
      fi
    done
  done <<< "${gpu_status}"

  log "[V14-WAIT] $(date '+%F %T') no safe GPU yet; sleeping ${POLL_SECONDS}s"
  sleep "${POLL_SECONDS}"
done
