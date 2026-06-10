#!/usr/bin/env python3
"""Diagnose prediction-vs-GT mask overlap outside the official AP summary."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from baseline_paths import FRAMES_BASE, LABELS_BASE
from evaluate import (
    N_CLASSES,
    find_gt_json,
    load_gt_json,
    mask_pearson,
    mask_soft_iou,
    render_annotation,
    sequence_name_from_prediction_path,
)


def _load_pred_json_unchecked(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("annotations", [])


def _group_by_frame(annots: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for annot in annots:
        grouped[int(annot["metadata_frame_index"])].append(annot)
    return grouped


def _render_all(annots: list[dict]) -> list[np.ndarray]:
    return [render_annotation(annot) for annot in annots]


def _finite_mean(values: list[float]) -> float | None:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return None
    return float(arr.mean())


def _percentile(values: list[float], q: float) -> float | None:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def _max_iou_against(
    pred_mask: np.ndarray,
    gt_masks: list[np.ndarray],
    gt_annots: list[dict],
) -> tuple[float, int | None]:
    best_iou = 0.0
    best_idx = None
    for idx, gt_mask in enumerate(gt_masks):
        iou = mask_soft_iou(pred_mask, gt_mask)
        if iou > best_iou:
            best_iou = float(iou)
            best_idx = idx
    return best_iou, best_idx


def _best_lag_same_class(
    pred_frame: int,
    pred_cls: int,
    pred_mask: np.ndarray,
    gt_by_frame: dict[int, list[dict]],
    gt_masks_by_frame: dict[int, list[np.ndarray]],
    max_lag: int,
) -> tuple[int, float]:
    best_lag = 0
    best_iou = 0.0
    for lag in range(-max_lag, max_lag + 1):
        frame = pred_frame + lag
        candidates = [
            (annot, mask)
            for annot, mask in zip(
                gt_by_frame.get(frame, []),
                gt_masks_by_frame.get(frame, []),
            )
            if int(annot["category_id"]) == pred_cls
        ]
        if not candidates:
            continue
        iou, _ = _max_iou_against(
            pred_mask,
            [mask for _, mask in candidates],
            [annot for annot, _ in candidates],
        )
        if iou > best_iou:
            best_iou = iou
            best_lag = lag
    return best_lag, best_iou


def _summarise(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": _finite_mean(values),
        "p50": _percentile(values, 50),
        "p75": _percentile(values, 75),
        "p90": _percentile(values, 90),
        "max": _percentile(values, 100),
    }


def diagnose(pred_dir: Path, gt_dir: Path, max_lag: int) -> dict:
    pred_files = sorted(p for p in pred_dir.glob("*.json") if not p.name.startswith("."))
    if not pred_files:
        raise FileNotFoundError(f"No prediction JSONs found in {pred_dir}")

    same_class_ious: list[float] = []
    agnostic_ious: list[float] = []
    lag_ious: list[float] = []
    pears: list[float] = []
    lag_counter: Counter[int] = Counter()
    confusion: Counter[tuple[int, int]] = Counter()
    pred_class_counts: Counter[int] = Counter()
    gt_class_counts: Counter[int] = Counter()
    pred_with_gt_same_frame = 0
    pred_with_gt_same_class_frame = 0
    pred_total = 0
    gt_total = 0
    seq_rows = []

    for pred_file in pred_files:
        seq_name = sequence_name_from_prediction_path(pred_file)
        gt_path = find_gt_json(seq_name, str(gt_dir))
        if gt_path is None:
            raise FileNotFoundError(f"GT not found for {seq_name} under {gt_dir}")

        pred_annots = _load_pred_json_unchecked(pred_file)
        gt_annots = load_gt_json(gt_path)
        pred_total += len(pred_annots)
        gt_total += len(gt_annots)

        pred_by_frame = _group_by_frame(pred_annots)
        gt_by_frame = _group_by_frame(gt_annots)
        gt_masks_by_frame = {
            frame: _render_all(items)
            for frame, items in gt_by_frame.items()
        }

        seq_same: list[float] = []
        seq_agnostic: list[float] = []
        for annot in gt_annots:
            cls = int(annot["category_id"])
            if 0 <= cls < N_CLASSES:
                gt_class_counts[cls] += 1

        for pred in pred_annots:
            pred_total_cls = int(pred["category_id"])
            pred_class_counts[pred_total_cls] += 1
            frame = int(pred["metadata_frame_index"])
            pmask = render_annotation(pred)
            gt_here = gt_by_frame.get(frame, [])
            gt_masks_here = gt_masks_by_frame.get(frame, [])
            if gt_here:
                pred_with_gt_same_frame += 1

            ag_iou, ag_idx = _max_iou_against(pmask, gt_masks_here, gt_here)
            agnostic_ious.append(ag_iou)
            seq_agnostic.append(ag_iou)
            if ag_idx is not None:
                gt_cls = int(gt_here[ag_idx]["category_id"])
                confusion[(pred_total_cls, gt_cls)] += 1

            same_candidates = [
                (g, m)
                for g, m in zip(gt_here, gt_masks_here)
                if int(g["category_id"]) == pred_total_cls
            ]
            if same_candidates:
                pred_with_gt_same_class_frame += 1
                sc_iou, sc_idx = _max_iou_against(
                    pmask,
                    [mask for _, mask in same_candidates],
                    [ann for ann, _ in same_candidates],
                )
                same_class_ious.append(sc_iou)
                seq_same.append(sc_iou)
                if sc_idx is not None:
                    pears.append(mask_pearson(
                        [mask for _, mask in same_candidates][sc_idx],
                        pmask,
                    ))
            else:
                same_class_ious.append(0.0)
                seq_same.append(0.0)

            best_lag, best_lag_iou = _best_lag_same_class(
                frame,
                pred_total_cls,
                pmask,
                gt_by_frame,
                gt_masks_by_frame,
                max_lag,
            )
            lag_counter[best_lag] += 1
            lag_ious.append(best_lag_iou)

        seq_rows.append({
            "seq": seq_name,
            "pred": len(pred_annots),
            "gt": len(gt_annots),
            "same_iou_mean": _finite_mean(seq_same),
            "same_iou_p90": _percentile(seq_same, 90),
            "same_iou_max": _percentile(seq_same, 100),
            "agnostic_iou_mean": _finite_mean(seq_agnostic),
            "agnostic_iou_p90": _percentile(seq_agnostic, 90),
            "agnostic_iou_max": _percentile(seq_agnostic, 100),
        })

    def _rate_at(values: list[float], thr: float) -> float:
        if not values:
            return 0.0
        return float(np.mean(np.asarray(values) >= thr))

    top_confusions = [
        {"pred_cls": pred, "gt_cls": gt, "count": count}
        for (pred, gt), count in confusion.most_common(20)
    ]

    return {
        "pred_dir": str(pred_dir),
        "gt_dir": str(gt_dir),
        "frames_base": str(FRAMES_BASE),
        "num_pred_files": len(pred_files),
        "pred_total": pred_total,
        "gt_total": gt_total,
        "pred_with_gt_same_frame_rate": pred_with_gt_same_frame / max(pred_total, 1),
        "pred_with_gt_same_class_frame_rate": pred_with_gt_same_class_frame / max(pred_total, 1),
        "same_class_iou": _summarise(same_class_ious),
        "agnostic_iou": _summarise(agnostic_ious),
        "best_lag_same_class_iou": _summarise(lag_ious),
        "same_class_iou_rate_ge_0_10": _rate_at(same_class_ious, 0.10),
        "same_class_iou_rate_ge_0_30": _rate_at(same_class_ious, 0.30),
        "same_class_iou_rate_ge_0_50": _rate_at(same_class_ious, 0.50),
        "agnostic_iou_rate_ge_0_10": _rate_at(agnostic_ious, 0.10),
        "agnostic_iou_rate_ge_0_30": _rate_at(agnostic_ious, 0.30),
        "agnostic_iou_rate_ge_0_50": _rate_at(agnostic_ious, 0.50),
        "best_lag_iou_rate_ge_0_50": _rate_at(lag_ious, 0.50),
        "pearson_same_class": _summarise(pears),
        "best_lag_counts": {str(k): int(v) for k, v in sorted(lag_counter.items())},
        "pred_class_counts": {str(k): int(v) for k, v in sorted(pred_class_counts.items())},
        "gt_class_counts": {str(k): int(v) for k, v in sorted(gt_class_counts.items())},
        "top_agnostic_confusions": top_confusions,
        "sequences": seq_rows,
    }


def _write_sequence_tsv(path: Path, rows: list[dict]) -> None:
    cols = [
        "seq",
        "pred",
        "gt",
        "same_iou_mean",
        "same_iou_p90",
        "same_iou_max",
        "agnostic_iou_mean",
        "agnostic_iou_p90",
        "agnostic_iou_max",
    ]
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for row in rows:
            values = []
            for col in cols:
                value = row.get(col)
                if isinstance(value, float):
                    values.append("nan" if math.isnan(value) else f"{value:.6g}")
                else:
                    values.append("" if value is None else str(value))
            fh.write("\t".join(values) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", default=LABELS_BASE)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_lag", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = diagnose(Path(args.pred_dir), Path(args.gt_dir), args.max_lag)

    with (out_dir / "iou_diagnosis.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    _write_sequence_tsv(out_dir / "iou_diagnosis_by_sequence.tsv", summary["sequences"])

    print(json.dumps({
        "pred_total": summary["pred_total"],
        "gt_total": summary["gt_total"],
        "same_class_iou": summary["same_class_iou"],
        "agnostic_iou": summary["agnostic_iou"],
        "same_class_iou_rate_ge_0_50": summary["same_class_iou_rate_ge_0_50"],
        "agnostic_iou_rate_ge_0_50": summary["agnostic_iou_rate_ge_0_50"],
        "pred_with_gt_same_frame_rate": summary["pred_with_gt_same_frame_rate"],
        "pred_with_gt_same_class_frame_rate": summary["pred_with_gt_same_class_frame_rate"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
