#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAIRS_RAW_ROOT="${STAIRS_RAW_ROOT:-${ROOT}/data_links/STAIRS26}"
STARSS_FRAMES="${STARSS_FRAMES:-${ROOT}/data_dcase2023_task3/frames_dev}"
OUT_ROOT="${DCASE2026_ACS_ROOT:-/home/dcase_task3/data/why/STAIRS26_ACS_20260426}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcase_task3/miniconda3/envs/av_sai_seld/bin/python}"

if [[ -e "${OUT_ROOT}/labels_dev/dev-train-sony_acs1" ]]; then
  echo "[ACS] Existing ACS dataset found: ${OUT_ROOT}"
  exit 0
fi

mkdir -p "$(dirname "${OUT_ROOT}")"

"${PYTHON_BIN}" "${ROOT}/prepare_stairs26_acs.py" \
  --stairs-root "${STAIRS_RAW_ROOT}" \
  --starss-frames "${STARSS_FRAMES}" \
  --out-root "${OUT_ROOT}" \
  --cases "${ACS_CASES:-1,2,3,4,5,6,7,8}"

echo "[ACS] Prepared: ${OUT_ROOT}"
