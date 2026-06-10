#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"
EXP_DIR="${EXP_DIR:-${ROOT}/experiments/clean_v7h_open_tight6_full_20260609_005018_g015}"
PRED_DIR="${PRED_DIR:-${EXP_DIR}/merged_preds}"
RUN_ID="${RUN_ID:-$(date '+%Y%m%d_%H%M%S')}"
EVAL_DIR="${EVAL_DIR:-${EXP_DIR}/eval_test_78_direct_${RUN_ID}}"
LOG="${LOG:-${EXP_DIR}/evaluate_78_direct_${RUN_ID}.log}"
ERR="${ERR:-${EXP_DIR}/evaluate_78_direct_${RUN_ID}.err}"
SUMMARY="${SUMMARY:-${EXP_DIR}/summary_78_direct_${RUN_ID}.tsv}"

STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"
FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${STAIRS26_ROOT}/frames_dev}"
LABELS_BASE="${DCASE2026_LABELS_BASE:-${STAIRS26_ROOT}/labels_dev}"

mkdir -p "${EVAL_DIR}"
cd "${ROOT}"

export LD_LIBRARY_PATH="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

{
  echo "[DIRECT-EVAL] START $(date '+%F %T')"
  echo "[DIRECT-EVAL] pred_dir=${PRED_DIR}"
  echo "[DIRECT-EVAL] eval_dir=${EVAL_DIR}"
  echo "[DIRECT-EVAL] summary=${SUMMARY}"

  pred_count="$(find "${PRED_DIR}" -maxdepth 1 -type f -name '*_inference.json' | wc -l)"
  oversize_count="$(find "${PRED_DIR}" -maxdepth 1 -type f -size +20M | wc -l)"
  echo "[DIRECT-EVAL] pred_count=${pred_count}"
  echo "[DIRECT-EVAL] oversize_count=${oversize_count}"
  if [[ "${pred_count}" -ne 78 ]]; then
    echo "[DIRECT-EVAL][ERROR] Expected 78 prediction files, got ${pred_count}" >&2
    exit 2
  fi
  if [[ "${oversize_count}" -ne 0 ]]; then
    echo "[DIRECT-EVAL][ERROR] Found ${oversize_count} JSON files >20MiB" >&2
    find "${PRED_DIR}" -maxdepth 1 -type f -size +20M -printf '%s %f\n' >&2
    exit 3
  fi

  "${PYTHON_BIN}" evaluate.py \
    --pred_dir "${PRED_DIR}" \
    --gt_dir "${LABELS_BASE}" \
    --frames_base "${FRAMES_BASE}" \
    --output_dir "${EVAL_DIR}" \
    --n_comp_seqs 0 \
    --num_workers "${DCASE2026_FULLTEST_EVAL_WORKERS:-1}"

  METRICS_JSON="${EVAL_DIR}/metrics.json" \
  MODEL_NAME="clean_v7h_open_tight6_full_78_direct" \
  SUMMARY="${SUMMARY}" \
  PRED_DIR="${PRED_DIR}" \
  "${PYTHON_BIN}" -c '
import json
import math
import os
from pathlib import Path

metrics_path = Path(os.environ["METRICS_JSON"])
summary_path = Path(os.environ["SUMMARY"])
pred_dir = Path(os.environ["PRED_DIR"])
with metrics_path.open("r", encoding="utf-8") as f:
    metrics = json.load(f)

sizes = [p.stat().st_size for p in sorted(pred_dir.glob("*_inference.json"))]
num_annotations = 0
for path in sorted(pred_dir.glob("*_inference.json")):
    with path.open("r", encoding="utf-8") as f:
        num_annotations += len(json.load(f).get("annotations", []))

keys = [
    "macro_mAP", "macro_AP50", "macro_AP75", "macro_pearson_r",
    "micro_mAP", "micro_AP50", "micro_AP75", "micro_pearson_r",
]
with summary_path.open("w", encoding="utf-8") as out:
    out.write(
        "model\t" + "\t".join(keys)
        + "\tnum_files\tnum_annotations\ttotal_json_mb\tmax_file_mb\toversize_files\tmetrics_json\tpred_dir\n"
    )
    values = []
    for key in keys:
        value = metrics.get(key)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            values.append("nan")
        else:
            values.append(f"{float(value):.8f}")
    total_mb = sum(sizes) / 1024.0 / 1024.0
    max_mb = (max(sizes) if sizes else 0) / 1024.0 / 1024.0
    oversize = sum(size > 20 * 1024 * 1024 for size in sizes)
    out.write(
        os.environ.get("MODEL_NAME", "clean_v7h_open_tight6_full_78_direct")
        + "\t" + "\t".join(values)
        + f"\t{len(sizes)}\t{num_annotations}\t{total_mb:.6f}\t{max_mb:.6f}\t{oversize}"
        + f"\t{metrics_path}\t{pred_dir}\n"
    )

print(summary_path)
print(summary_path.read_text())
'

  echo "[DIRECT-EVAL] DONE $(date '+%F %T')"
} > "${LOG}" 2> "${ERR}"
