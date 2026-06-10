#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "${AV_SAI_SELD_ROOT}"

if [[ "${1:-}" == "" ]]; then
  echo "Usage: $0 /path/to/pred_dir [output_dir]" >&2
  exit 2
fi

PRED_DIR="$1"
OUT_DIR="${2:-${AV_SAI_SELD_ROOT}/experiments/eval_existing_predictions_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" evaluate.py \
  --pred_dir "${PRED_DIR}" \
  --gt_dir "${DCASE2026_LABELS_BASE}" \
  --frames_base "${DCASE2026_FRAMES_BASE}" \
  --output_dir "${OUT_DIR}" \
  --n_comp_seqs 0 \
  --num_workers "${DCASE2026_FULLTEST_EVAL_WORKERS:-8}"

echo "metrics_json=${OUT_DIR}/metrics.json"
