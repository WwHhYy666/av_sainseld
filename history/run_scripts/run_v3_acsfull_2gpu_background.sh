#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AV_SAI_SELD_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,7}"
export DCASE2026_RUN_STAMP="${DCASE2026_RUN_STAMP:-$(date +%Y%m%d_%H%M%S)_acs120k}"
export DCASE2026_EXP_NAME="${DCASE2026_EXP_NAME:-formal_v3_resnetconformer_acs120k_ddp2_nodevtest}"

export DCASE2026_STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"
export DCASE2026_FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${DCASE2026_STAIRS26_ROOT}/frames_dev}"
export DCASE2026_LABELS_BASE="${DCASE2026_LABELS_BASE:-${DCASE2026_STAIRS26_ROOT}/labels_dev}"
export DCASE2026_MIC_BASE="${DCASE2026_MIC_BASE:-${DCASE2026_STAIRS26_ROOT}/eigen_dev}"

export DCASE2026_DEVTEST_EVAL="${DCASE2026_DEVTEST_EVAL:-0}"
export DCASE2026_NUM_EPOCHS="${DCASE2026_NUM_EPOCHS:-20}"
export DCASE2026_PATIENCE="${DCASE2026_PATIENCE:-5}"
export DCASE2026_BATCH_SIZE="${DCASE2026_BATCH_SIZE:-12}"
export DCASE2026_NUM_WORKERS="${DCASE2026_NUM_WORKERS:-0}"
export DCASE2026_VAL_FRAMES_PER_EPOCH="${DCASE2026_VAL_FRAMES_PER_EPOCH:-15000}"
export DCASE2026_FIXED_VAL_SUBSET="${DCASE2026_FIXED_VAL_SUBSET:-1}"
export DCASE2026_VAL_SUBSET_SEED="${DCASE2026_VAL_SUBSET_SEED:-20260426}"
export DCASE2026_SAVE_EVERY_EPOCH="${DCASE2026_SAVE_EVERY_EPOCH:-1}"
export DCASE2026_TRAIN_FRAMES_PER_EPOCH="${DCASE2026_TRAIN_FRAMES_PER_EPOCH:-120000}"

export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/lib:${LD_LIBRARY_PATH:-}"

PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"

echo "[ACS-120K] $(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[ACS-120K] exp_name=${DCASE2026_EXP_NAME}"
echo "[ACS-120K] data root=${DCASE2026_STAIRS26_ROOT}"
echo "[ACS-120K] train_frames/epoch=${DCASE2026_TRAIN_FRAMES_PER_EPOCH} val_frames/epoch=${DCASE2026_VAL_FRAMES_PER_EPOCH}"
echo "[ACS-120K] epochs=${DCASE2026_NUM_EPOCHS} batch/rank=${DCASE2026_BATCH_SIZE} devtest_eval=${DCASE2026_DEVTEST_EVAL}"
echo "[ACS-120K] prebuilding dataset caches"
"${PYTHON_BIN}" prebuild_stairs26_cache.py \
  --fixed-val-subset \
  --val-frames-per-epoch "${DCASE2026_VAL_FRAMES_PER_EPOCH}" \
  --val-subset-seed "${DCASE2026_VAL_SUBSET_SEED}"

echo "[ACS-120K] $(date) launching DDP training"
exec bash "${SCRIPT_DIR}/run_v2aux_full_2gpu_background.sh" "${DCASE2026_EXP_NAME}"
