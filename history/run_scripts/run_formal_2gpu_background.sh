#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AV_SAI_SELD_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"
TORCHRUN_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/torchrun"

EXP_NAME="${1:-formal_full_dp2}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,6}"
export LD_LIBRARY_PATH="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/lib:${LD_LIBRARY_PATH:-}"

export DCASE2026_BATCH_SIZE="${DCASE2026_BATCH_SIZE:-16}"
export DCASE2026_NUM_WORKERS="${DCASE2026_NUM_WORKERS:-8}"
export DCASE2026_GPU_ACOUSTIC="${DCASE2026_GPU_ACOUSTIC:-1}"
export DCASE2026_GPU_RGB_PREP="${DCASE2026_GPU_RGB_PREP:-1}"
export DCASE2026_FAST_UPLAM="${DCASE2026_FAST_UPLAM:-1}"
export DCASE2026_USE_DDP="${DCASE2026_USE_DDP:-1}"
export DCASE2026_RUN_STAMP="${DCASE2026_RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

cd "${ROOT}"

VISIBLE_GPU_COUNT="$("${PYTHON_BIN}" -c "import os; print(len([d for d in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if d.strip()]))")"

if [[ "${DCASE2026_USE_DDP}" == "1" && "${VISIBLE_GPU_COUNT}" -gt 1 ]]; then
  exec taskset -c 0-24 "${TORCHRUN_BIN}" --standalone --nproc_per_node="${VISIBLE_GPU_COUNT}" train.py --exp_name "${EXP_NAME}"
fi

exec taskset -c 0-24 "${PYTHON_BIN}" train.py --exp_name "${EXP_NAME}"
