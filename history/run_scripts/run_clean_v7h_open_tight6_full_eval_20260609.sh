#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python"

GPUS_CSV="${GPUS_CSV:-0,1,5}"
CHUNK_SIZE="${CHUNK_SIZE:-4}"
MODEL_NAME="${MODEL_NAME:-clean_v7h_open_tight6_full}"
SOURCE_EXP="${SOURCE_EXP:-${ROOT}/experiments/formal_v7h_dense_eval_loss3_acs120k_fastcache_20260525_2022_v7h_acs120k_g45}"
CKPT="${CKPT:-${SOURCE_EXP}/energy_seg_best.pth}"
STAMP="${STAMP:-$(date '+%Y%m%d_%H%M%S')}"
EXP_DIR="${EXP_DIR:-${ROOT}/experiments/clean_v7h_open_tight6_full_${STAMP}_g${GPUS_CSV//,/}}"
CHUNK_ROOT="${EXP_DIR}/chunks"
MERGED_PRED_DIR="${EXP_DIR}/merged_preds"
EVAL_DIR="${EXP_DIR}/eval_test"

STAIRS26_ROOT="${DCASE2026_STAIRS26_ROOT:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426}"
FRAMES_BASE="${DCASE2026_FRAMES_BASE:-${STAIRS26_ROOT}/frames_dev}"
LABELS_BASE="${DCASE2026_LABELS_BASE:-${STAIRS26_ROOT}/labels_dev}"
MIC_BASE="${DCASE2026_MIC_BASE:-${STAIRS26_ROOT}/eigen_dev}"

mkdir -p "${EXP_DIR}" "${CHUNK_ROOT}" "${MERGED_PRED_DIR}" "${EVAL_DIR}"
cd "${ROOT}"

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

IFS=',' read -r -a GPUS <<< "${GPUS_CSV}"
if [[ "${#GPUS[@]}" -lt 1 ]]; then
  echo "[ERROR] GPUS_CSV must contain at least one GPU id" >&2
  exit 2
fi
if [[ "${CHUNK_SIZE}" -lt 1 ]]; then
  echo "[ERROR] CHUNK_SIZE must be >= 1" >&2
  exit 2
fi

SEQ_FILE="${EXP_DIR}/test_sequences.txt"
"${PYTHON_BIN}" - <<'PY' > "${SEQ_FILE}"
from baseline_paths import FRAMES_BASE, LABELS_BASE
from model import get_sequence_infos

for _json, _seq_dir, seq_name in get_sequence_infos("test", LABELS_BASE, FRAMES_BASE):
    print(seq_name)
PY

mapfile -t ALL_SEQS < "${SEQ_FILE}"
N_SEQ="${#ALL_SEQS[@]}"
N_GPU="${#GPUS[@]}"
if [[ "${N_SEQ}" -lt 1 ]]; then
  echo "[ERROR] No test sequences discovered." >&2
  exit 3
fi

cat > "${EXP_DIR}/run_metadata.txt" <<META
model=${MODEL_NAME}
source_exp=${SOURCE_EXP}
checkpoint=${CKPT}
gpus_csv=${GPUS_CSV}
chunk_size=${CHUNK_SIZE}
num_sequences=${N_SEQ}
frames_base=${FRAMES_BASE}
labels_base=${LABELS_BASE}
merged_pred_dir=${MERGED_PRED_DIR}
eval_dir=${EVAL_DIR}
variant_name_regex=^hull_k100_rel0p20_pad1_open_tight6$
split=test
preset=compact
energy_source=roi
energy_top_ks=100
region_rel_thrs=0.20
region_pads=1
raw_score_thr=0.005
raw_max_dets_per_class=16
internal_score_thr=0.0
internal_detections_per_img=300
max_json_mb=19.5
META

echo "[CLEAN-V7H-OPEN-FULL] START $(date '+%F %T')"
echo "[CLEAN-V7H-OPEN-FULL] sequences=${N_SEQ} gpus=${GPUS_CSV} chunk_size=${CHUNK_SIZE}"
echo "[CLEAN-V7H-OPEN-FULL] checkpoint=${CKPT}"
echo "[CLEAN-V7H-OPEN-FULL] output=${EXP_DIR}"

PIDS=()
for shard_idx in "${!GPUS[@]}"; do
  gpu="${GPUS[$shard_idx]}"
  shard_log="${EXP_DIR}/shard${shard_idx}_gpu${gpu}.log"
  shard_err="${EXP_DIR}/shard${shard_idx}_gpu${gpu}.err"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    chunk_seqs=()
    chunk_idx=0
    for seq_idx in "${!ALL_SEQS[@]}"; do
      if (( seq_idx % N_GPU != shard_idx )); then
        continue
      fi
      chunk_seqs+=("${ALL_SEQS[$seq_idx]}")
      if (( ${#chunk_seqs[@]} == CHUNK_SIZE )); then
        chunk_dir="${CHUNK_ROOT}/shard${shard_idx}_gpu${gpu}_chunk$(printf '%03d' "${chunk_idx}")"
        seqs_csv="$(IFS=,; echo "${chunk_seqs[*]}")"
        echo "[SHARD ${shard_idx}] chunk=${chunk_idx} gpu=${gpu} seqs=${seqs_csv}"
        "${PYTHON_BIN}" sweep_hull_postprocess.py \
          --infer_dir "${ROOT}" \
          --exp_dir "${SOURCE_EXP}" \
          --checkpoint "${CKPT}" \
          --out_dir "${chunk_dir}" \
          --split test \
          --seqs "${seqs_csv}" \
          --batch_size "${DCASE2026_FULLTEST_BATCH_SIZE:-1}" \
          --num_workers "${DCASE2026_FULLTEST_NUM_WORKERS:-0}" \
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
        chunk_seqs=()
        chunk_idx=$((chunk_idx + 1))
      fi
    done
    if (( ${#chunk_seqs[@]} > 0 )); then
      chunk_dir="${CHUNK_ROOT}/shard${shard_idx}_gpu${gpu}_chunk$(printf '%03d' "${chunk_idx}")"
      seqs_csv="$(IFS=,; echo "${chunk_seqs[*]}")"
      echo "[SHARD ${shard_idx}] chunk=${chunk_idx} gpu=${gpu} seqs=${seqs_csv}"
      "${PYTHON_BIN}" sweep_hull_postprocess.py \
        --infer_dir "${ROOT}" \
        --exp_dir "${SOURCE_EXP}" \
        --checkpoint "${CKPT}" \
        --out_dir "${chunk_dir}" \
        --split test \
        --seqs "${seqs_csv}" \
        --batch_size "${DCASE2026_FULLTEST_BATCH_SIZE:-1}" \
        --num_workers "${DCASE2026_FULLTEST_NUM_WORKERS:-0}" \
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
    fi
  ) > "${shard_log}" 2> "${shard_err}" &
  PIDS+=("$!")
done

failed=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if [[ "${failed}" -ne 0 ]]; then
  echo "[ERROR] At least one shard failed. Inspect ${EXP_DIR}/shard*_gpu*.err" >&2
  exit 4
fi

find "${CHUNK_ROOT}" -path '*/hull_k100_rel0p20_pad1_open_tight6/preds/*_inference.json' \
  -exec cp -f {} "${MERGED_PRED_DIR}/" \;

pred_count="$(find "${MERGED_PRED_DIR}" -maxdepth 1 -type f -name '*_inference.json' | wc -l)"
echo "[CLEAN-V7H-OPEN-FULL] merged_predictions=${pred_count}/${N_SEQ}"
if [[ "${pred_count}" -ne "${N_SEQ}" ]]; then
  echo "[ERROR] Prediction count mismatch after merge." >&2
  exit 5
fi

echo "[CLEAN-V7H-OPEN-FULL] Evaluate START $(date '+%F %T')"
"${PYTHON_BIN}" evaluate.py \
  --pred_dir "${MERGED_PRED_DIR}" \
  --gt_dir "${LABELS_BASE}" \
  --frames_base "${FRAMES_BASE}" \
  --output_dir "${EVAL_DIR}" \
  --n_comp_seqs 0 \
  --num_workers "${DCASE2026_FULLTEST_EVAL_WORKERS:-8}" \
  > "${EXP_DIR}/evaluate.log" 2> "${EXP_DIR}/evaluate.err"

METRICS_JSON="${EVAL_DIR}/metrics.json" MODEL_NAME="${MODEL_NAME}" EXP_DIR="${EXP_DIR}" MERGED_PRED_DIR="${MERGED_PRED_DIR}" "${PYTHON_BIN}" - <<'PY'
import json
import math
import os
from pathlib import Path

metrics_path = Path(os.environ["METRICS_JSON"])
with metrics_path.open("r", encoding="utf-8") as f:
    metrics = json.load(f)

pred_dir = Path(os.environ["MERGED_PRED_DIR"])
sizes = [p.stat().st_size for p in sorted(pred_dir.glob("*_inference.json"))]
num_annotations = 0
for path in sorted(pred_dir.glob("*_inference.json")):
    with path.open("r", encoding="utf-8") as f:
        num_annotations += len(json.load(f).get("annotations", []))

keys = [
    "macro_mAP", "macro_AP50", "macro_AP75", "macro_pearson_r",
    "micro_mAP", "micro_AP50", "micro_AP75", "micro_pearson_r",
]
summary_path = Path(os.environ["EXP_DIR"]) / "summary.tsv"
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
        os.environ.get("MODEL_NAME", "clean_v7h_open_tight6_full")
        + "\t" + "\t".join(values)
        + f"\t{len(sizes)}\t{num_annotations}\t{total_mb:.6f}\t{max_mb:.6f}\t{oversize}"
        + f"\t{metrics_path}\t{pred_dir}\n"
    )

print("[CLEAN-V7H-OPEN-FULL] Metrics brief")
for key in keys:
    print(f"  {key}: {metrics.get(key)}")
print(f"  num_files: {len(sizes)}")
print(f"  num_annotations: {num_annotations}")
print(f"  total_json_mb: {sum(sizes) / 1024.0 / 1024.0:.6f}")
print(f"  max_file_mb: {(max(sizes) if sizes else 0) / 1024.0 / 1024.0:.6f}")
print(f"  metrics_json: {metrics_path}")
print(f"  summary_tsv: {summary_path}")
PY

echo "[CLEAN-V7H-OPEN-FULL] DONE $(date '+%F %T')"
