#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"

GPU_ID="${GPU_ID:-7}"
MODEL_NAME="${MODEL_NAME:-fair_v11_anchor_best_epoch2}"
SOURCE_EXP="${SOURCE_EXP:-${ROOT}/experiments/fair_v11_export_anchor_20260604_180500_fair_v11_anchor_g1_b1}"
CKPT="${CKPT:-${SOURCE_EXP}/energy_seg_best.pth}"
EXP_DIR="${EXP_DIR:-${ROOT}/experiments/official_eval_fair_v11_anchor_best_full_20260604_tmux_g${GPU_ID}}"
PRED_DIR="${PRED_DIR:-${EXP_DIR}/preds_test_hull}"
EVAL_DIR="${EVAL_DIR:-${EXP_DIR}/eval_test_hull}"

STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"
FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${STAIRS26_ROOT}/frames_dev}"
LABELS_BASE="${DCASE2026_LABELS_BASE:-${STAIRS26_ROOT}/labels_dev}"
MIC_BASE="${DCASE2026_MIC_BASE:-${STAIRS26_ROOT}/eigen_dev}"

mkdir -p "${EXP_DIR}" "${PRED_DIR}" "${EVAL_DIR}"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export LD_LIBRARY_PATH="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

export DCASE2026_STAIRS26_ROOT="${STAIRS26_ROOT}"
export DCASE2026_FRAMES_BASE="${FRAMES_BASE}"
export DCASE2026_LABELS_BASE="${LABELS_BASE}"
export DCASE2026_MIC_BASE="${MIC_BASE}"
export DCASE2026_UPLAM_CHECKPOINT="${DCASE2026_UPLAM_CHECKPOINT:-${ROOT}/UpLAM.pth}"

cat > "${EXP_DIR}/run_metadata.txt" <<META
model=${MODEL_NAME}
source_exp=${SOURCE_EXP}
checkpoint=${CKPT}
cuda_visible_devices=${CUDA_VISIBLE_DEVICES}
frames_base=${FRAMES_BASE}
labels_base=${LABELS_BASE}
pred_dir=${PRED_DIR}
eval_dir=${EVAL_DIR}
score_thr=${DCASE2026_FULLTEST_SCORE_THR:-0.35}
nms_iou_thr=${DCASE2026_FULLTEST_NMS_IOU_THR:-0.30}
max_dets_per_class=${DCASE2026_FULLTEST_MAX_DETS_PER_CLASS:-3}
min_hits=${DCASE2026_FULLTEST_MIN_HITS:-2}
track_mean_score_thr=0.0
track_peak_score_thr=0.0
energy_export_mode=${DCASE2026_FULLTEST_ENERGY_EXPORT_MODE:-hull}
energy_source=${DCASE2026_FULLTEST_ENERGY_SOURCE:-roi}
energy_top_k=${DCASE2026_FULLTEST_ENERGY_TOP_K:-100}
energy_export_thr=${DCASE2026_FULLTEST_ENERGY_EXPORT_THR:-0.10}
energy_region_rel_thr=${DCASE2026_FULLTEST_REGION_REL_THR:-0.20}
energy_region_pad=${DCASE2026_FULLTEST_REGION_PAD:-1}
max_json_mb=${DCASE2026_FULLTEST_MAX_JSON_MB:-19.5}
META

echo "[FAIR-V11-FULL] START $(date '+%F %T')"
echo "[FAIR-V11-FULL] GPU=${CUDA_VISIBLE_DEVICES}"
echo "[FAIR-V11-FULL] checkpoint=${CKPT}"
echo "[FAIR-V11-FULL] output=${EXP_DIR}"

"${PYTHON_BIN}" run_inference.py \
  --exp_dir "${SOURCE_EXP}" \
  --checkpoint "${CKPT}" \
  --out_dir "${PRED_DIR}" \
  --split test \
  --batch_size "${DCASE2026_FULLTEST_BATCH_SIZE:-1}" \
  --num_workers "${DCASE2026_FULLTEST_NUM_WORKERS:-0}" \
  --score_thr "${DCASE2026_FULLTEST_SCORE_THR:-0.35}" \
  --nms_iou_thr "${DCASE2026_FULLTEST_NMS_IOU_THR:-0.30}" \
  --max_dets_per_class "${DCASE2026_FULLTEST_MAX_DETS_PER_CLASS:-3}" \
  --min_hits "${DCASE2026_FULLTEST_MIN_HITS:-2}" \
  --track_mean_score_thr 0.0 \
  --track_peak_score_thr 0.0 \
  --energy_top_k "${DCASE2026_FULLTEST_ENERGY_TOP_K:-100}" \
  --energy_export_thr "${DCASE2026_FULLTEST_ENERGY_EXPORT_THR:-0.10}" \
  --energy_source "${DCASE2026_FULLTEST_ENERGY_SOURCE:-roi}" \
  --energy_export_mode "${DCASE2026_FULLTEST_ENERGY_EXPORT_MODE:-hull}" \
  --energy_region_rel_thr "${DCASE2026_FULLTEST_REGION_REL_THR:-0.20}" \
  --energy_region_pad "${DCASE2026_FULLTEST_REGION_PAD:-1}" \
  --max_json_mb "${DCASE2026_FULLTEST_MAX_JSON_MB:-19.5}" \
  --iou_thr "${DCASE2026_FULLTEST_TRACK_IOU_THR:-0.30}" \
  --max_age "${DCASE2026_FULLTEST_MAX_AGE:-5}" \
  --coast_decay "${DCASE2026_FULLTEST_COAST_DECAY:-0.90}" \
  --gpu_acoustic

echo "[FAIR-V11-FULL] Evaluate START $(date '+%F %T')"
"${PYTHON_BIN}" evaluate.py \
  --pred_dir "${PRED_DIR}" \
  --gt_dir "${LABELS_BASE}" \
  --frames_base "${FRAMES_BASE}" \
  --output_dir "${EVAL_DIR}" \
  --n_comp_seqs 0 \
  --num_workers "${DCASE2026_FULLTEST_EVAL_WORKERS:-8}"

METRICS_JSON="${EVAL_DIR}/metrics.json" MODEL_NAME="${MODEL_NAME}" "${PYTHON_BIN}" - <<'PY'
import json
import os

path = os.environ["METRICS_JSON"]
with open(path, "r", encoding="utf-8") as f:
    m = json.load(f)

keys = [
    "macro_mAP", "macro_AP50", "macro_AP75", "macro_pearson_r",
    "micro_mAP", "micro_AP50", "micro_AP75", "micro_pearson_r",
]
summary_path = os.path.join(os.path.dirname(os.path.dirname(path)), "summary.tsv")
with open(summary_path, "w", encoding="utf-8") as out:
    out.write("model\t" + "\t".join(keys) + "\tmetrics_json\n")
    values = []
    for key in keys:
        value = m.get(key)
        values.append("nan" if value is None else f"{float(value):.8f}")
    out.write(os.environ.get("MODEL_NAME", "fair_v11_anchor_best_epoch2") + "\t" + "\t".join(values) + "\t" + path + "\n")

print("[FAIR-V11-FULL] Metrics brief")
for key in keys:
    print(f"  {key}: {m.get(key)}")
print(f"  metrics_json: {path}")
print(f"  summary_tsv: {summary_path}")
PY

echo "[FAIR-V11-FULL] DONE $(date '+%F %T')"
