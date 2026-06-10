#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"

EXP_DIR="${ROOT}/experiments/clean_v7h_open_tight6_full_20260609_005018_g015"
SOURCE_EXP="${ROOT}/experiments/formal_v7h_dense_eval_loss3_acs120k_fastcache_20260525_2022_v7h_acs120k_g45"
CKPT="${SOURCE_EXP}/energy_seg_best.pth"
OUT_DIR="${EXP_DIR}/rerun_missing_20260609_101757/seq_fold4_room8_mix006_retry_gpu5"
LOG="${EXP_DIR}/rerun_missing_20260609_101757/fold4_room8_mix006_retry_gpu5.log"
ERR="${EXP_DIR}/rerun_missing_20260609_101757/fold4_room8_mix006_retry_gpu5.err"

STAIRS26_ROOT="/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426"

cd "${ROOT}"
mkdir -p "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES=5
export LD_LIBRARY_PATH="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
export DCASE2026_STAIRS26_ROOT="${STAIRS26_ROOT}"
export DCASE2026_FRAMES_BASE="${STAIRS26_ROOT}/frames_dev"
export DCASE2026_LABELS_BASE="${STAIRS26_ROOT}/labels_dev"
export DCASE2026_MIC_BASE="${STAIRS26_ROOT}/eigen_dev"
export DCASE2026_UPLAM_CHECKPOINT="${ROOT}/UpLAM.pth"

{
  echo "[START] $(date '+%F %T')"
  echo "[CUDA] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  "${PYTHON_BIN}" -c 'import torch; print("[CUDA]", torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO_CUDA")'
  "${PYTHON_BIN}" sweep_hull_postprocess.py \
    --infer_dir "${ROOT}" \
    --exp_dir "${SOURCE_EXP}" \
    --checkpoint "${CKPT}" \
    --out_dir "${OUT_DIR}" \
    --split test \
    --seqs fold4_room8_mix006 \
    --batch_size 1 \
    --num_workers 0 \
    --gpu_acoustic \
    --preset compact \
    --energy_source roi \
    --energy_top_ks 100 \
    --region_rel_thrs 0.20 \
    --region_pads 1 \
    --variant_name_regex '^hull_k100_rel0p20_pad1_open_tight6$' \
    --max_json_mb 19.5 \
    --internal_score_thr 0.0 \
    --internal_nms 0.50 \
    --internal_detections_per_img 300 \
    --raw_score_thr 0.005 \
    --raw_nms_iou_thr 0.50 \
    --raw_max_dets_per_class 16 \
    --raw_iou_thr 0.30 \
    --raw_max_age 5 \
    --coast_decay 0.90 \
    --n_comp_seqs 0 \
    --n_comp_frames 0 \
    --quiet_eval
  echo "[DONE] $(date '+%F %T')"
} >"${LOG}" 2>"${ERR}"
