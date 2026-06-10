#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"

PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"

export LD_LIBRARY_PATH="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

choose_gpu() {
  local target_gpus="${DCASE2026_TARGET_GPUS:-0,1,6,7,5,4,2,3}"
  local min_free="${DCASE2026_MIN_FREE_MIB:-12000}"
  local max_util="${DCASE2026_MAX_GPU_UTIL:-35}"
  local wait_seconds="${DCASE2026_GPU_WAIT_SECONDS:-60}"
  local query idx free util want best_idx best_free found

  while true; do
    query="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)"
    best_idx=""
    best_free=0
    IFS=$'\n'
    for line in ${query}; do
      idx="$(echo "${line}" | awk -F, '{gsub(/ /, "", $1); print $1}')"
      free="$(echo "${line}" | awk -F, '{gsub(/ /, "", $2); print $2}')"
      util="$(echo "${line}" | awk -F, '{gsub(/ /, "", $3); print $3}')"
      found=0
      IFS=',' read -ra wanted <<< "${target_gpus}"
      for want in "${wanted[@]}"; do
        want="${want// /}"
        if [[ "${idx}" == "${want}" ]]; then
          found=1
          break
        fi
      done
      [[ "${found}" == "1" ]] || continue
      if (( free > best_free )); then
        best_free="${free}"
        best_idx="${idx}"
      fi
      if (( free >= min_free && util <= max_util )); then
        echo "${idx}"
        return 0
      fi
    done
    echo "[WAIT] No GPU in {${target_gpus}} has >=${min_free} MiB free and util<=${max_util}%. Best=${best_idx:-none}:${best_free} MiB. Sleeping ${wait_seconds}s." >&2
    sleep "${wait_seconds}"
  done
}

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  SELECTED_GPU="$(choose_gpu)"
  export CUDA_VISIBLE_DEVICES="${SELECTED_GPU}"
else
  SELECTED_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
fi

EXP_NAME="${DCASE2026_EXP_NAME:-formal_v7m_acs3_peakpos_teacher23fallback_continue20}"
RUN_STAMP="${DCASE2026_RUN_STAMP:-$(date +%Y%m%d_%H%M%S)_v7m_continue20_autogpu_b1}"
export DCASE2026_RUN_STAMP="${RUN_STAMP}"
EXP_DIR="${ROOT}/experiments/${EXP_NAME}_${RUN_STAMP}"

export DCASE2026_STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"
export DCASE2026_FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${DCASE2026_STAIRS26_ROOT}/frames_dev}"
export DCASE2026_LABELS_BASE="${DCASE2026_LABELS_BASE:-${DCASE2026_STAIRS26_ROOT}/labels_dev}"
export DCASE2026_MIC_BASE="${DCASE2026_MIC_BASE:-${DCASE2026_STAIRS26_ROOT}/eigen_dev}"
export DCASE2026_DATASET_CACHE_DIR="${DCASE2026_DATASET_CACHE_DIR:-/data/yishuoyang/av_seld_dataset_cache/dcase2026_task3_acs_iou_top100_fast_20260506}"
export DCASE2026_UPLAM_CHECKPOINT="${DCASE2026_UPLAM_CHECKPOINT:-${ROOT}/UpLAM.pth}"
export DCASE2026_TRAIN_SPLIT_REGEX="${DCASE2026_TRAIN_SPLIT_REGEX:-^dev-train-(sony|tau)_acs3$}"

export DCASE2026_INIT_CHECKPOINT="${DCASE2026_INIT_CHECKPOINT:-${ROOT}/experiments/formal_v7m_acs3_peakpos_teacher23fallback_long_20260528_173436_v7m_acs3_peakpos_long_g7_b1/epoch_checkpoints/energy_seg_epoch_010.pth}"

export DCASE2026_USE_DDP="${DCASE2026_USE_DDP:-0}"
export DCASE2026_NUM_EPOCHS="${DCASE2026_NUM_EPOCHS:-20}"
export DCASE2026_PATIENCE="${DCASE2026_PATIENCE:-25}"
export DCASE2026_BATCH_SIZE="${DCASE2026_BATCH_SIZE:-1}"
export DCASE2026_NUM_WORKERS="${DCASE2026_NUM_WORKERS:-0}"
export DCASE2026_CACHE_MAX="${DCASE2026_CACHE_MAX:-8}"
export DCASE2026_PIN_MEMORY="${DCASE2026_PIN_MEMORY:-0}"
export DCASE2026_TRAIN_FRAMES_PER_EPOCH="${DCASE2026_TRAIN_FRAMES_PER_EPOCH:-2000}"
export DCASE2026_VAL_FRAMES_PER_EPOCH="${DCASE2026_VAL_FRAMES_PER_EPOCH:-500}"
export DCASE2026_FIXED_TRAIN_SUBSET="${DCASE2026_FIXED_TRAIN_SUBSET:-0}"
export DCASE2026_FIXED_VAL_SUBSET="${DCASE2026_FIXED_VAL_SUBSET:-1}"
export DCASE2026_VAL_SUBSET_SEED="${DCASE2026_VAL_SUBSET_SEED:-20260528}"
export DCASE2026_SAVE_EVERY_EPOCH="${DCASE2026_SAVE_EVERY_EPOCH:-1}"
export DCASE2026_DEVTEST_EVAL="${DCASE2026_DEVTEST_EVAL:-0}"

export DCASE2026_GPU_ACOUSTIC="${DCASE2026_GPU_ACOUSTIC:-1}"
export DCASE2026_GPU_RGB_PREP="${DCASE2026_GPU_RGB_PREP:-1}"
export DCASE2026_FAST_UPLAM="${DCASE2026_FAST_UPLAM:-1}"
export DCASE2026_TF32="${DCASE2026_TF32:-1}"

export DCASE2026_DET_FUSION_MODE="${DCASE2026_DET_FUSION_MODE:-hybrid}"
export DCASE2026_FUSION_SCALE_INIT="${DCASE2026_FUSION_SCALE_INIT:--4.0}"
export DCASE2026_USE_ROI_CMAF="${DCASE2026_USE_ROI_CMAF:-1}"
export DCASE2026_ROI_CMAF_SCALE_INIT="${DCASE2026_ROI_CMAF_SCALE_INIT:--3.0}"
export DCASE2026_USE_RESNET_CONFORMER="${DCASE2026_USE_RESNET_CONFORMER:-1}"
export DCASE2026_RESNET_CONFORMER_LAYERS="${DCASE2026_RESNET_CONFORMER_LAYERS:-2}"
export DCASE2026_RESNET_CONFORMER_FFN_DIM="${DCASE2026_RESNET_CONFORMER_FFN_DIM:-1024}"
export DCASE2026_RESNET_CONFORMER_KERNEL_SIZE="${DCASE2026_RESNET_CONFORMER_KERNEL_SIZE:-31}"
export DCASE2026_RESNET_CONFORMER_DROPOUT="${DCASE2026_RESNET_CONFORMER_DROPOUT:-0.10}"
export DCASE2026_RESNET_CONFORMER_SCALE_INIT="${DCASE2026_RESNET_CONFORMER_SCALE_INIT:--4.0}"
export DCASE2026_RESNET_CONFORMER_TARGET="${DCASE2026_RESNET_CONFORMER_TARGET:-roi}"

export DCASE2026_ANNOTATION_TARGET_MODE="${DCASE2026_ANNOTATION_TARGET_MODE:-dense_eval}"
export DCASE2026_TEACHER23_CSV_DIR="${DCASE2026_TEACHER23_CSV_DIR:-/home/yishuoyang/AV-SELD/output/full_resnet_conformer_e20_20260402_234300_best7_eval_20260415/0.000050}"
export DCASE2026_TEACHER23_POS_LOSS_W="${DCASE2026_TEACHER23_POS_LOSS_W:-2.0}"
export DCASE2026_TEACHER23_SIGMA_PX="${DCASE2026_TEACHER23_SIGMA_PX:-4.0}"
export DCASE2026_TEACHER23_FALLBACK_GT_PEAK="${DCASE2026_TEACHER23_FALLBACK_GT_PEAK:-1}"

export DCASE2026_TRAIN_SCOPE="${DCASE2026_TRAIN_SCOPE:-energy_heads}"
export DCASE2026_TRAIN_EVAL_BEHAVIOR="${DCASE2026_TRAIN_EVAL_BEHAVIOR:-1}"
export DCASE2026_DISABLE_AUGMENTATION="${DCASE2026_DISABLE_AUGMENTATION:-1}"
export DCASE2026_GT_BOX_JITTER_FRAC="${DCASE2026_GT_BOX_JITTER_FRAC:-0.0}"

export DCASE2026_DET_LOSS_WEIGHT="${DCASE2026_DET_LOSS_WEIGHT:-0.0}"
export DCASE2026_ROI_CLS_LOSS_WEIGHT="${DCASE2026_ROI_CLS_LOSS_WEIGHT:-0.0}"
export DCASE2026_ROI_GT_AUX_LOSS_WEIGHT="${DCASE2026_ROI_GT_AUX_LOSS_WEIGHT:-0.0}"
export DCASE2026_DISTANCE_LOSS_WEIGHT="${DCASE2026_DISTANCE_LOSS_WEIGHT:-0.0}"
export DCASE2026_ROI_CLASS_WEIGHT_MODE="${DCASE2026_ROI_CLASS_WEIGHT_MODE:-none}"
export DCASE2026_ROI_CLASS_MAX_WEIGHT="${DCASE2026_ROI_CLASS_MAX_WEIGHT:-1.0}"
export DCASE2026_ROI_BG_LOSS_WEIGHT="${DCASE2026_ROI_BG_LOSS_WEIGHT:-1.0}"
export DCASE2026_ROI_LOGIT_ADJ_TAU="${DCASE2026_ROI_LOGIT_ADJ_TAU:-0.0}"
export DCASE2026_ROI_INFER_LOGIT_ADJ_TAU="${DCASE2026_ROI_INFER_LOGIT_ADJ_TAU:-0.0}"
export DCASE2026_ROI_LABEL_SMOOTHING="${DCASE2026_ROI_LABEL_SMOOTHING:-0.02}"

export DCASE2026_ENERGY_ANNOT_W="${DCASE2026_ENERGY_ANNOT_W:-25.0}"
export DCASE2026_ENERGY_MASK_LOSS_WEIGHT="${DCASE2026_ENERGY_MASK_LOSS_WEIGHT:-3.0}"
export DCASE2026_ENERGY_MASK_IOU_W="${DCASE2026_ENERGY_MASK_IOU_W:-1.0}"
export DCASE2026_ENERGY_MASK_BCE_W="${DCASE2026_ENERGY_MASK_BCE_W:-0.75}"
export DCASE2026_ENERGY_MASK_BCE_POS_W="${DCASE2026_ENERGY_MASK_BCE_POS_W:-12.0}"
export DCASE2026_FULLMAP_ANNOT_W="${DCASE2026_FULLMAP_ANNOT_W:-80.0}"
export DCASE2026_FULLMAP_LOSS_WEIGHT="${DCASE2026_FULLMAP_LOSS_WEIGHT:-30.0}"
export DCASE2026_FULLMAP_MASK_IOU_W="${DCASE2026_FULLMAP_MASK_IOU_W:-0.75}"
export DCASE2026_FULLMAP_MASK_BCE_W="${DCASE2026_FULLMAP_MASK_BCE_W:-0.35}"
export DCASE2026_FULLMAP_MASK_BCE_POS_W="${DCASE2026_FULLMAP_MASK_BCE_POS_W:-16.0}"

export DCASE2026_FREEZE_RPN="${DCASE2026_FREEZE_RPN:-1}"
export DCASE2026_RPN_LR_MULT="${DCASE2026_RPN_LR_MULT:-0.0}"
export DCASE2026_BOX_HEAD_LR_MULT="${DCASE2026_BOX_HEAD_LR_MULT:-0.0}"
export DCASE2026_BOX_PRED_LR_MULT="${DCASE2026_BOX_PRED_LR_MULT:-0.0}"
export DCASE2026_FPN_LR_MULT="${DCASE2026_FPN_LR_MULT:-0.0}"
export DCASE2026_ROI_FUSION_LR_MULT="${DCASE2026_ROI_FUSION_LR_MULT:-0.0}"
export DCASE2026_RESNET_CONFORMER_LR_MULT="${DCASE2026_RESNET_CONFORMER_LR_MULT:-0.0}"
export DCASE2026_CUSTOM_LR_MULT="${DCASE2026_CUSTOM_LR_MULT:-0.25}"
export DCASE2026_UNFREEZE_LAYER4_EPOCH="${DCASE2026_UNFREEZE_LAYER4_EPOCH:-99}"
export DCASE2026_UNFREEZE_LAYER3_EPOCH="${DCASE2026_UNFREEZE_LAYER3_EPOCH:-99}"

echo "[V7M-CONT20] START $(date '+%F %T')"
echo "[V7M-CONT20] selected_gpu=${SELECTED_GPU} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[V7M-CONT20] exp_dir=${EXP_DIR}"
echo "[V7M-CONT20] init=${DCASE2026_INIT_CHECKPOINT}"
echo "[V7M-CONT20] epochs=${DCASE2026_NUM_EPOCHS} patience=${DCASE2026_PATIENCE} batch=${DCASE2026_BATCH_SIZE}"
echo "[V7M-CONT20] frames train=${DCASE2026_TRAIN_FRAMES_PER_EPOCH} val=${DCASE2026_VAL_FRAMES_PER_EPOCH}"
echo "[V7M-CONT20] train_split_regex=${DCASE2026_TRAIN_SPLIT_REGEX:-off}"
echo "[V7M-CONT20] custom_lr_mult=${DCASE2026_CUSTOM_LR_MULT}"

if [[ "${DCASE2026_DRY_RUN:-0}" == "1" ]]; then
  echo "[V7M-CONT20] Dry run requested; not launching training."
  exit 0
fi

taskset -c 0-24 "${PYTHON_BIN}" train.py --exp_name "${EXP_NAME}"

EVAL_CKPT="${DCASE2026_FULLTEST_CHECKPOINT:-${EXP_DIR}/energy_seg_best.pth}"
if [[ ! -f "${EVAL_CKPT}" ]]; then
  echo "[V7M-CONT20] Missing eval checkpoint: ${EVAL_CKPT}" >&2
  exit 3
fi

EVAL_STAMP="$(date +%Y%m%d_%H%M%S)"
EVAL_ROOT="${DCASE2026_FULLTEST_ROOT:-${ROOT}/experiments/postprocess_hull_full_${EVAL_STAMP}_v7m_continue20_best_roi_rel020_gpu${SELECTED_GPU}_b1}"
PRED_DIR="${EVAL_ROOT}/preds_test_hull"
EVAL_DIR="${EVAL_ROOT}/eval_test_hull"
mkdir -p "${EVAL_ROOT}" "${PRED_DIR}" "${EVAL_DIR}"

{
  printf 'train_exp_dir=%s\n' "${EXP_DIR}"
  printf 'eval_checkpoint=%s\n' "${EVAL_CKPT}"
  printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}"
  printf 'energy_export_mode=hull\n'
  printf 'energy_source=roi\n'
  printf 'energy_top_k=100\n'
  printf 'energy_region_rel_thr=0.20\n'
  printf 'energy_region_pad=1\n'
} > "${EVAL_ROOT}/run_metadata.txt"

echo "[V7M-CONT20] Full-test inference START $(date '+%F %T')"
taskset -c 0-24 "${PYTHON_BIN}" run_inference.py \
  --exp_dir "${EVAL_ROOT}" \
  --checkpoint "${EVAL_CKPT}" \
  --out_dir "${PRED_DIR}" \
  --split test \
  --batch_size "${DCASE2026_FULLTEST_BATCH_SIZE:-1}" \
  --num_workers "${DCASE2026_FULLTEST_NUM_WORKERS:-0}" \
  --score_thr "${DCASE2026_FULLTEST_SCORE_THR:-0.25}" \
  --nms_iou_thr "${DCASE2026_FULLTEST_NMS_IOU_THR:-0.30}" \
  --max_dets_per_class "${DCASE2026_FULLTEST_MAX_DETS_PER_CLASS:-4}" \
  --min_hits "${DCASE2026_FULLTEST_MIN_HITS:-2}" \
  --track_mean_score_thr "${DCASE2026_FULLTEST_TRACK_MEAN_SCORE_THR:-0.20}" \
  --track_peak_score_thr "${DCASE2026_FULLTEST_TRACK_PEAK_SCORE_THR:-0.35}" \
  --track_mean_score_thr_by_class "${DCASE2026_FULLTEST_TRACK_MEAN_SCORE_THR_BY_CLASS:-Music:0.15,Domestic sounds:0.18,Female speech:0.25,Male speech:0.25}" \
  --track_peak_score_thr_by_class "${DCASE2026_FULLTEST_TRACK_PEAK_SCORE_THR_BY_CLASS:-Music:0.25,Domestic sounds:0.30,Female speech:0.40,Male speech:0.40}" \
  --max_total_dets_per_frame "${DCASE2026_FULLTEST_MAX_TOTAL_DETS_PER_FRAME:-6}" \
  --max_total_dets_per_frame_by_class "${DCASE2026_FULLTEST_MAX_TOTAL_DETS_PER_FRAME_BY_CLASS:-Female speech:1,Male speech:1,Domestic sounds:1,Music:2}" \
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

echo "[V7M-CONT20] Full-test evaluate START $(date '+%F %T')"
taskset -c 0-24 "${PYTHON_BIN}" evaluate.py \
  --pred_dir "${PRED_DIR}" \
  --gt_dir "${DCASE2026_LABELS_BASE}" \
  --frames_base "${DCASE2026_FRAMES_BASE}" \
  --output_dir "${EVAL_DIR}" \
  --n_comp_seqs "${DCASE2026_FULLTEST_N_COMP_SEQS:-3}" \
  --n_comp_frames "${DCASE2026_FULLTEST_N_COMP_FRAMES:-8}"

METRICS_JSON="${EVAL_DIR}/metrics.json" "${PYTHON_BIN}" - <<'PY'
import json
import os

path = os.environ["METRICS_JSON"]
with open(path, "r", encoding="utf-8") as fh:
    m = json.load(fh)
keys = [
    "macro_mAP", "macro_AP50", "macro_AP75",
    "micro_mAP", "micro_AP50", "micro_AP75",
    "macro_pearson_r", "micro_pearson_r",
]
print("[V7M-CONT20] Metrics brief")
for key in keys:
    print(f"  {key}: {m.get(key)}")
print(f"  metrics_json: {path}")
PY

echo "[V7M-CONT20] DONE $(date '+%F %T')"
echo "[V7M-CONT20] train_exp_dir=${EXP_DIR}"
echo "[V7M-CONT20] fulltest_root=${EVAL_ROOT}"
