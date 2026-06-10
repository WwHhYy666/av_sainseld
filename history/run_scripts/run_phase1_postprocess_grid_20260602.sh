#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"
STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export DCASE2026_STAIRS26_ROOT="${STAIRS26_ROOT}"
export DCASE2026_FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${STAIRS26_ROOT}/frames_dev}"
export DCASE2026_LABELS_BASE="${DCASE2026_LABELS_BASE:-${STAIRS26_ROOT}/labels_dev}"
export DCASE2026_MIC_BASE="${DCASE2026_MIC_BASE:-${STAIRS26_ROOT}/eigen_dev}"
export FRAMES_BASE="${DCASE2026_FRAMES_BASE}"
export LABELS_BASE="${DCASE2026_LABELS_BASE}"
export MIC_BASE="${DCASE2026_MIC_BASE}"
export PYTHONUNBUFFERED=1

cd "${ROOT}"

run_grid() {
  local name="$1"
  local exp_dir="$2"
  local checkpoint="$3"
  local out_dir="${ROOT}/experiments/phase1_postprocess_grid_20260602/${name}"

  echo "[PHASE1-GRID] name=${name}"
  echo "[PHASE1-GRID] exp_dir=${exp_dir}"
  echo "[PHASE1-GRID] checkpoint=${checkpoint}"
  echo "[PHASE1-GRID] out=${out_dir}"

  "${PYTHON_BIN}" sweep_hull_postprocess.py \
    --infer_dir "${ROOT}" \
    --exp_dir "${exp_dir}" \
    --checkpoint "${checkpoint}" \
    --out_dir "${out_dir}" \
    --split dev-test \
    --batch_size "${PHASE1_GRID_BATCH_SIZE:-1}" \
    --num_workers "${PHASE1_GRID_NUM_WORKERS:-0}" \
    --gpu_acoustic \
    --preset compact \
    --energy_source roi \
    --energy_top_ks "${PHASE1_GRID_ENERGY_TOP_KS:-100}" \
    --region_rel_thrs "${PHASE1_GRID_REGION_REL_THRS:-0.20}" \
    --region_pads "${PHASE1_GRID_REGION_PADS:-1}" \
    --include_region \
    --max_json_mb 19.5 \
    --internal_score_thr 0.0 \
    --internal_nms 0.50 \
    --internal_detections_per_img 300 \
    --raw_score_thr 0.005 \
    --raw_nms_iou_thr 0.50 \
    --raw_max_dets_per_class 16 \
    --n_comp_seqs 0 \
    --n_comp_frames 0
}

run_grid \
  "v5b_gtauxoff_acs120k" \
  "${ROOT}/experiments/formal_v5b_gtauxoff_acs120k_ddp2_fastcache_20260518_v5b_gtauxoff_g01_w4_b12_120k" \
  "${ROOT}/experiments/formal_v5b_gtauxoff_acs120k_ddp2_fastcache_20260518_v5b_gtauxoff_g01_w4_b12_120k/energy_seg_best.pth"

if [[ "${PHASE1_GRID_INCLUDE_V7H:-1}" == "1" ]]; then
  run_grid \
    "v7h_acs120k" \
    "${ROOT}/experiments/formal_v7h_dense_eval_loss3_acs120k_fastcache_20260525_2022_v7h_acs120k_g45" \
    "${ROOT}/experiments/formal_v7h_dense_eval_loss3_acs120k_fastcache_20260525_2022_v7h_acs120k_g45/energy_seg_best.pth"
fi

echo "[PHASE1-GRID] done: ${ROOT}/experiments/phase1_postprocess_grid_20260602"
