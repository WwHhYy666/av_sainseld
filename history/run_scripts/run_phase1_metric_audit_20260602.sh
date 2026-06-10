#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"
STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"

export DCASE2026_STAIRS26_ROOT="${STAIRS26_ROOT}"
export DCASE2026_FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${STAIRS26_ROOT}/frames_dev}"
export DCASE2026_LABELS_BASE="${DCASE2026_LABELS_BASE:-${STAIRS26_ROOT}/labels_dev}"
export DCASE2026_MIC_BASE="${DCASE2026_MIC_BASE:-${STAIRS26_ROOT}/eigen_dev}"
export FRAMES_BASE="${DCASE2026_FRAMES_BASE}"
export LABELS_BASE="${DCASE2026_LABELS_BASE}"
export MIC_BASE="${DCASE2026_MIC_BASE}"

OUT_DIR="${ROOT}/experiments/phase1_metric_audit_20260602"
mkdir -p "${OUT_DIR}"
cd "${ROOT}"

echo "[PHASE1-AUDIT] root=${ROOT}"
echo "[PHASE1-AUDIT] labels=${DCASE2026_LABELS_BASE}"
echo "[PHASE1-AUDIT] frames=${DCASE2026_FRAMES_BASE}"
echo "[PHASE1-AUDIT] out=${OUT_DIR}"

"${PYTHON_BIN}" eval_harness.py \
  --registry "${ROOT}/experiment_registry_20260602.json" \
  --out_dir "${OUT_DIR}" \
  --gt_dir "${DCASE2026_LABELS_BASE}" \
  --frames_base "${DCASE2026_FRAMES_BASE}" \
  --evaluator "${ROOT}/evaluate.py" \
  --num_workers "${EVAL_NUM_WORKERS:-8}" \
  --max_json_mb 20.0

echo "[PHASE1-AUDIT] summary=${OUT_DIR}/summary.tsv"
echo "[PHASE1-AUDIT] report=${OUT_DIR}/report.md"
