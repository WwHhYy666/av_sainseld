#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"
GT_DIR="/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426/labels_dev"
FRAMES_BASE="/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426/frames_dev"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-8}"
OUT_ROOT="${ROOT}/experiments/official_eval_author529_sweepbest_full_20260601"
SUMMARY="${OUT_ROOT}/summary.tsv"

mkdir -p "${OUT_ROOT}"
cd "${ROOT}"

cat > "${SUMMARY}" <<'TSV'
model	macro_mAP	macro_AP50	macro_AP75	macro_pearson_r	micro_mAP	micro_AP50	micro_AP75	micro_pearson_r	pred_dir	metrics_json
TSV

run_eval() {
  local name="$1"
  local pred_dir="$2"
  local out_dir="${OUT_ROOT}/${name}"
  local log="${OUT_ROOT}/${name}.log"
  mkdir -p "${out_dir}"
  echo "[EVAL] ${name}"
  echo "[EVAL] pred_dir=${pred_dir}"
  "${PYTHON_BIN}" evaluate.py \
    --pred_dir "${pred_dir}" \
    --gt_dir "${GT_DIR}" \
    --frames_base "${FRAMES_BASE}" \
    --output_dir "${out_dir}" \
    --n_comp_seqs 0 \
    --num_workers "${EVAL_NUM_WORKERS}" \
    > "${log}" 2>&1
  "${PYTHON_BIN}" - "$name" "$pred_dir" "${out_dir}/metrics.json" "${SUMMARY}" <<'PY'
import json
import sys

name, pred_dir, metrics_path, summary_path = sys.argv[1:5]
with open(metrics_path) as f:
    m = json.load(f)

def fmt(key):
    value = m.get(key)
    if value is None:
        return "nan"
    return f"{float(value):.8f}"

row = [
    name,
    fmt("macro_mAP"),
    fmt("macro_AP50"),
    fmt("macro_AP75"),
    fmt("macro_pearson_r"),
    fmt("micro_mAP"),
    fmt("micro_AP50"),
    fmt("micro_AP75"),
    fmt("micro_pearson_r"),
    pred_dir,
    metrics_path,
]
with open(summary_path, "a") as f:
    f.write("\t".join(row) + "\n")
PY
}

SWEEP="${ROOT}/experiments/postprocess_gatecap_sweep_20260525_1208"

run_eval "baseline0420_sweepbest_loose_noclass8" \
  "${SWEEP}/baseline0420/hull_k100_rel0p15_pad0_loose_noclass8/preds"

run_eval "v5b_sweepbest_open_tight6" \
  "${SWEEP}/v5b/hull_k100_rel0p15_pad0_open_tight6/preds"

run_eval "v7h_sweepbest_open_tight6" \
  "${SWEEP}/v7h/hull_k100_rel0p20_pad1_open_tight6/preds"

echo "[DONE] ${SUMMARY}"
