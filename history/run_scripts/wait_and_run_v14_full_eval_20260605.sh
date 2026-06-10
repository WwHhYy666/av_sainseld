#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"

POLL_SECONDS="${POLL_SECONDS:-120}"
GPU_LIST="${GPU_LIST:-1,3,6}"
MAX_USED_MB="${MAX_USED_MB:-6000}"
MAX_UTIL="${MAX_UTIL:-25}"
LOG_PATH="${LOG_PATH:-${ROOT}/experiments/v14_full_eval_waiter_20260605.log}"
MIN_CKPT_MTIME_EPOCH="${MIN_CKPT_MTIME_EPOCH:-$(date +%s)}"

log() {
  echo "$*" >> "${LOG_PATH}"
}

latest_v14_exp() {
  find "${ROOT}/experiments" -maxdepth 1 -type d \
    -name 'formal_v14_weakclass_expert_*' \
    -exec test -f '{}/energy_seg_best.pth' ';' -print \
    | while read -r exp; do
        ckpt="${exp}/energy_seg_best.pth"
        mtime="$(stat -c %Y "${ckpt}" 2>/dev/null || echo 0)"
        if [[ "${mtime}" -ge "${MIN_CKPT_MTIME_EPOCH}" ]]; then
          printf '%s\t%s\n' "${mtime}" "${exp}"
        fi
      done \
    | sort -n \
    | tail -1 \
    | cut -f2-
}

gpu_list_safe() {
  local status idx used util wanted gpu ok_count
  status="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>&1)" || {
    log "[V14-EVAL-WAIT] $(date '+%F %T') nvidia-smi failed: ${status}"
    return 1
  }
  log "[V14-EVAL-WAIT] $(date '+%F %T') gpu status: ${status//$'\n'/ | }"
  ok_count=0
  IFS=',' read -ra wanted <<< "${GPU_LIST}"
  for gpu in "${wanted[@]}"; do
    gpu="$(echo "${gpu}" | xargs)"
    while IFS=, read -r idx used util; do
      idx="$(echo "${idx}" | xargs)"
      used="$(echo "${used}" | xargs)"
      util="$(echo "${util}" | xargs)"
      if [[ "${idx}" == "${gpu}" && "${used}" -le "${MAX_USED_MB}" && "${util}" -le "${MAX_UTIL}" ]]; then
        ok_count=$((ok_count + 1))
        break
      fi
    done <<< "${status}"
  done
  [[ "${ok_count}" -eq "${#wanted[@]}" ]]
}

log "[V14-EVAL-WAIT] START $(date '+%F %T')"
log "[V14-EVAL-WAIT] gpu_list=${GPU_LIST} max_used_mb=${MAX_USED_MB} max_util=${MAX_UTIL} poll=${POLL_SECONDS}s"
log "[V14-EVAL-WAIT] min_ckpt_mtime_epoch=${MIN_CKPT_MTIME_EPOCH}"

while true; do
  source_exp="$(latest_v14_exp || true)"
  if [[ -z "${source_exp}" ]]; then
    log "[V14-EVAL-WAIT] $(date '+%F %T') no fresh v14 checkpoint yet"
    sleep "${POLL_SECONDS}"
    continue
  fi

  if [[ ! -f "${source_exp}/train.log" ]]; then
    log "[V14-EVAL-WAIT] $(date '+%F %T') checkpoint found but train.log missing: ${source_exp}"
    sleep "${POLL_SECONDS}"
    continue
  fi

  if ! grep -q "\[DONE\]" "${source_exp}/train.log"; then
    log "[V14-EVAL-WAIT] $(date '+%F %T') checkpoint found but training not done yet: ${source_exp}"
    sleep "${POLL_SECONDS}"
    continue
  fi

  if ! gpu_list_safe; then
    log "[V14-EVAL-WAIT] $(date '+%F %T') eval GPUs not safe yet; sleeping"
    sleep "${POLL_SECONDS}"
    continue
  fi

  log "[V14-EVAL-WAIT] $(date '+%F %T') launching full eval for ${source_exp}"
  export SOURCE_EXP="${source_exp}"
  export GPUS_CSV="${GPU_LIST}"
  exec "${ROOT}/history/run_scripts/run_v14_full_eval_and_hybrid_20260605.sh" >> "${LOG_PATH}" 2>&1
done
