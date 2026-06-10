#!/usr/bin/env bash
set -euo pipefail

ROOT="${AV_SAI_SELD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcase_task3/miniconda3/envs/av_sai_seld/bin/python}"

cd "${ROOT}"

latest_v14_exp() {
  find "${ROOT}/experiments" -maxdepth 1 -type d \
    -name 'formal_v14_weakclass_expert_*' \
    -exec test -f '{}/energy_seg_best.pth' ';' -print \
    | sort \
    | tail -1
}

SOURCE_EXP="${SOURCE_EXP:-$(latest_v14_exp)}"
if [[ -z "${SOURCE_EXP}" ]]; then
  echo "[V14-EVAL] No v14 experiment with energy_seg_best.pth found." >&2
  exit 2
fi

CKPT="${CKPT:-${SOURCE_EXP}/energy_seg_best.pth}"
if [[ ! -f "${CKPT}" ]]; then
  echo "[V14-EVAL] Missing checkpoint: ${CKPT}" >&2
  exit 3
fi

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
MODEL_NAME="${MODEL_NAME:-v14_weakclass_best_full}"
GPUS_CSV="${GPUS_CSV:-1,3,6}"
EXP_DIR="${EXP_DIR:-${ROOT}/experiments/official_eval_v14_weakclass_full_${RUN_STAMP}_g${GPUS_CSV//,/}}"
RAW_EVAL_DIR="${EXP_DIR}/raw"
RAW_PRED_DIR="${RAW_EVAL_DIR}/merged_preds"

V12_PRED_DIR="${V12_PRED_DIR:-${ROOT}/experiments/official_eval_v12_guarded_best_full_20260605_parallel_g13/merged_preds}"
LABELS_BASE="${DCASE2026_LABELS_BASE:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426/labels_dev}"
FRAMES_BASE="${DCASE2026_FRAMES_BASE:-/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426/frames_dev}"

export LD_LIBRARY_PATH="$(dirname "$(dirname "${PYTHON_BIN}")")/lib:${LD_LIBRARY_PATH:-}"
export GPUS_CSV MODEL_NAME SOURCE_EXP CKPT
export EXP_DIR="${RAW_EVAL_DIR}"
export DCASE2026_FULLTEST_SCORE_THR="${DCASE2026_FULLTEST_SCORE_THR:-0.35}"
export DCASE2026_FULLTEST_NMS_IOU_THR="${DCASE2026_FULLTEST_NMS_IOU_THR:-0.30}"
export DCASE2026_FULLTEST_MAX_DETS_PER_CLASS="${DCASE2026_FULLTEST_MAX_DETS_PER_CLASS:-3}"
export DCASE2026_FULLTEST_MIN_HITS="${DCASE2026_FULLTEST_MIN_HITS:-2}"
export DCASE2026_FULLTEST_ENERGY_EXPORT_MODE="${DCASE2026_FULLTEST_ENERGY_EXPORT_MODE:-hull}"
export DCASE2026_FULLTEST_ENERGY_SOURCE="${DCASE2026_FULLTEST_ENERGY_SOURCE:-roi}"
export DCASE2026_FULLTEST_ENERGY_TOP_K="${DCASE2026_FULLTEST_ENERGY_TOP_K:-100}"
export DCASE2026_FULLTEST_REGION_REL_THR="${DCASE2026_FULLTEST_REGION_REL_THR:-0.20}"
export DCASE2026_FULLTEST_REGION_PAD="${DCASE2026_FULLTEST_REGION_PAD:-1}"
export DCASE2026_FULLTEST_MAX_JSON_MB="${DCASE2026_FULLTEST_MAX_JSON_MB:-19.5}"
export DCASE2026_FULLTEST_BATCH_SIZE="${DCASE2026_FULLTEST_BATCH_SIZE:-1}"
export DCASE2026_FULLTEST_NUM_WORKERS="${DCASE2026_FULLTEST_NUM_WORKERS:-0}"
export DCASE2026_FULLTEST_EVAL_WORKERS="${DCASE2026_FULLTEST_EVAL_WORKERS:-8}"

mkdir -p "${EXP_DIR}" "${RAW_EVAL_DIR}"

cat > "${EXP_DIR}/run_metadata.txt" <<META
source_exp=${SOURCE_EXP}
checkpoint=${CKPT}
v12_pred_dir=${V12_PRED_DIR}
gpus_csv=${GPUS_CSV}
score_thr=${DCASE2026_FULLTEST_SCORE_THR}
nms_iou_thr=${DCASE2026_FULLTEST_NMS_IOU_THR}
max_dets_per_class=${DCASE2026_FULLTEST_MAX_DETS_PER_CLASS}
min_hits=${DCASE2026_FULLTEST_MIN_HITS}
energy_export_mode=${DCASE2026_FULLTEST_ENERGY_EXPORT_MODE}
energy_source=${DCASE2026_FULLTEST_ENERGY_SOURCE}
energy_top_k=${DCASE2026_FULLTEST_ENERGY_TOP_K}
region_rel_thr=${DCASE2026_FULLTEST_REGION_REL_THR}
region_pad=${DCASE2026_FULLTEST_REGION_PAD}
max_json_mb=${DCASE2026_FULLTEST_MAX_JSON_MB}
META

echo "[V14-EVAL] Raw full eval START $(date '+%F %T')"
echo "[V14-EVAL] source=${SOURCE_EXP}"
echo "[V14-EVAL] ckpt=${CKPT}"
echo "[V14-EVAL] out=${EXP_DIR}"
bash "${ROOT}/history/run_scripts/run_fair_v11_anchor_full_eval_parallel_20260604.sh"

if [[ ! -d "${V12_PRED_DIR}" ]]; then
  echo "[V14-EVAL] Missing v12 prediction dir for hybrid: ${V12_PRED_DIR}" >&2
  exit 4
fi

for variant in water_only water_bell; do
  case "${variant}" in
    water_only)
      classes="10"
      caps="10:1"
      ;;
    water_bell)
      classes="10,11"
      caps="10:1,11:1"
      ;;
  esac
  variant_dir="${EXP_DIR}/${variant}"
  echo "[V14-EVAL] Hybrid ${variant} START $(date '+%F %T')"
  "${PYTHON_BIN}" hybridize_prediction_dirs.py \
    --base-pred-dir "${V12_PRED_DIR}" \
    --weak-pred-dir "${RAW_PRED_DIR}" \
    --out-dir "${variant_dir}" \
    --classes "${classes}" \
    --mode replace \
    --per-frame-class-cap "${caps}"
  "${PYTHON_BIN}" evaluate.py \
    --pred_dir "${variant_dir}/inference_outputs" \
    --gt_dir "${LABELS_BASE}" \
    --frames_base "${FRAMES_BASE}" \
    --output_dir "${variant_dir}/eval_test_hull" \
    --n_comp_seqs 0 \
    --num_workers "${DCASE2026_FULLTEST_EVAL_WORKERS}"
done

EXP_DIR="${EXP_DIR}" RAW_METRICS="${RAW_EVAL_DIR}/eval_test_hull/metrics.json" \
V12_METRICS="${ROOT}/experiments/official_eval_v12_guarded_best_full_20260605_parallel_g13/eval_test_hull/metrics.json" \
"${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

exp = Path(os.environ["EXP_DIR"])
rows = []
paths = [
    ("v12_base", Path(os.environ["V12_METRICS"])),
    ("v14_raw", Path(os.environ["RAW_METRICS"])),
    ("v12_plus_v14_water", exp / "water_only" / "eval_test_hull" / "metrics.json"),
    ("v12_plus_v14_water_bell", exp / "water_bell" / "eval_test_hull" / "metrics.json"),
]
base = None
for name, path in paths:
    if not path.is_file():
        rows.append((name, None, path))
        continue
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if base is None and name == "v12_base":
        base = metrics
    rows.append((name, metrics, path))

cols = [
    "model",
    "macro_mAP",
    "micro_mAP",
    "macro_AP50",
    "macro_AP75",
    "macro_pearson_r",
    "water_mAP",
    "bell_mAP",
    "delta_macro_vs_v12",
    "delta_micro_vs_v12",
    "metrics_json",
]
out = exp / "summary.tsv"
with out.open("w", encoding="utf-8") as fh:
    fh.write("\t".join(cols) + "\n")
    for name, metrics, path in rows:
        if metrics is None:
            fh.write(name + "\t" + "\t".join(["missing"] * (len(cols) - 2)) + f"\t{path}\n")
            continue
        per = metrics.get("per_class", {})
        water = per.get("Water tap") or per.get("Water tap/shower") or {}
        bell = per.get("Bell") or {}
        delta_macro = ""
        delta_micro = ""
        if base is not None:
            delta_macro = f"{float(metrics['macro_mAP']) - float(base['macro_mAP']):+.9f}"
            delta_micro = f"{float(metrics['micro_mAP']) - float(base['micro_mAP']):+.9f}"
        vals = [
            name,
            f"{float(metrics['macro_mAP']):.9f}",
            f"{float(metrics['micro_mAP']):.9f}",
            f"{float(metrics['macro_AP50']):.9f}",
            f"{float(metrics['macro_AP75']):.9f}",
            f"{float(metrics['macro_pearson_r']):.9f}",
            f"{float(water.get('mAP', 'nan')):.9f}",
            f"{float(bell.get('mAP', 'nan')):.9f}",
            delta_macro,
            delta_micro,
            str(path),
        ]
        fh.write("\t".join(vals) + "\n")

print(f"[V14-EVAL] summary: {out}")
print(out.read_text(encoding="utf-8"))
PY

echo "[V14-EVAL] DONE $(date '+%F %T')"
