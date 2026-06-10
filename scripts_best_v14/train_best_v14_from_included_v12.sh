#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "${AV_SAI_SELD_ROOT}"

ACS_ROOT="${DCASE2026_ACS_ROOT:-/home/dcase_task3/data/why/STAIRS26_ACS_20260426}"
if [[ ! -d "${ACS_ROOT}/labels_dev/dev-train-sony_acs1" ]]; then
  echo "[ERROR] v14 training requires the STAIRS26 ACS augmented train splits." >&2
  echo "[ERROR] Expected: ${ACS_ROOT}/labels_dev/dev-train-sony_acs1" >&2
  echo "[ERROR] Build or link it with: bash scripts_best_v14/prepare_local_acs_dataset.sh" >&2
  exit 3
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export DCASE2026_STAIRS26_ROOT="${ACS_ROOT}"
export DCASE2026_FRAMES_BASE="${ACS_ROOT}/frames_dev"
export DCASE2026_LABELS_BASE="${ACS_ROOT}/labels_dev"
export DCASE2026_MIC_BASE="${ACS_ROOT}/eigen_dev"
export DCASE2026_INIT_CHECKPOINT="${DCASE2026_INIT_CHECKPOINT:-${AV_SAI_SELD_ROOT}/experiments/formal_v12_v11best_guarded_energy_20260605_001004_v12_v11best_guarded_g3_b1/energy_seg_best.pth}"
export DCASE2026_RUN_STAMP="${DCASE2026_RUN_STAMP:-$(date +%Y%m%d_%H%M%S)_v14_weak_water_bell_g${CUDA_VISIBLE_DEVICES//,/}_b1_repro}"

exec bash "${AV_SAI_SELD_ROOT}/history/run_scripts/launch_v14_weakclass_expert_20260605.sh"
