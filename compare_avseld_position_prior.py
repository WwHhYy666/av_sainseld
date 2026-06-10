#!/usr/bin/env python3
"""Compare AV-SELD 2023-style DOA predictions against SAI-SELD JSON peaks.

The comparison is intentionally position-focused:
  - GT position is the maximum-intensity point of each STAIRS26 annotation.
  - 26 JSON prediction position is the maximum-intensity segmentation point.
  - AV-SELD CSV prediction position is the output unit vector converted to az/el.
  - Matching is per sequence/frame/class using Hungarian assignment on angular
    distance. A prediction is counted as a hit if the matched angle <= threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


CLASS_NAMES = [
    "Female speech",
    "Male speech",
    "Clapping",
    "Telephone",
    "Laughter",
    "Domestic sounds",
    "Walk / footsteps",
    "Door open/close",
    "Music",
    "Musical instrument",
    "Water tap",
    "Bell",
    "Knock",
]


def wrap_azimuth(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def px_to_azel(x: float, y: float) -> tuple[float, float]:
    # STAIRS26 JSON masks use x=180 at az=0, with increasing image x moving
    # toward negative SELD azimuth.  This is mirrored relative to the usual
    # equirectangular formula x=az+180.
    az = wrap_azimuth(180.0 - float(x))
    el = 90.0 - float(y)
    return az, el


def azel_to_unit(az: float, el: float) -> np.ndarray:
    azr = math.radians(az)
    elr = math.radians(el)
    return np.array(
        [math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)],
        dtype=np.float64,
    )


def unit_to_azel(x: float, y: float, z: float) -> tuple[float, float]:
    v = np.array([x, y, z], dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1e-8:
        return 0.0, 0.0
    v = v / n
    az = math.degrees(math.atan2(v[1], v[0]))
    el = math.degrees(math.asin(float(np.clip(v[2], -1.0, 1.0))))
    return az, el


def angular_distance_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    va = azel_to_unit(*a)
    vb = azel_to_unit(*b)
    dot = float(np.clip(np.dot(va, vb), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def gt_path_for_seq(labels_root: Path, seq: str) -> Path | None:
    direct = labels_root / f"{seq}_std.json"
    if direct.exists():
        return direct
    for p in labels_root.rglob(f"{seq}_std.json"):
        return p
    return None


def peak_from_segmentation(segmentation) -> tuple[float, float] | None:
    best = None
    for poly in segmentation or []:
        for triplet in poly or []:
            if len(triplet) < 3:
                continue
            x, y, e = float(triplet[0]), float(triplet[1]), float(triplet[2])
            if best is None or e > best[2]:
                best = (x, y, e)
    if best is None:
        return None
    return px_to_azel(best[0], best[1])


def load_gt(labels_root: Path, seqs: list[str]):
    out = defaultdict(list)
    for seq in seqs:
        path = gt_path_for_seq(labels_root, seq)
        if path is None:
            continue
        data = json.load(path.open())
        for ann in data.get("annotations", []):
            peak = peak_from_segmentation(ann.get("segmentation"))
            if peak is None:
                continue
            out[(seq, int(ann["metadata_frame_index"]), int(ann["category_id"]))].append(peak)
    return out


def load_json_preds(pred_dir: Path, seq_filter: set[str] | None = None):
    out = defaultdict(list)
    for path in sorted(pred_dir.glob("*.json")):
        seq = path.stem
        if seq.endswith("_inference"):
            seq = seq[: -len("_inference")]
        if seq_filter is not None and seq not in seq_filter:
            continue
        data = json.load(path.open())
        for ann in data.get("annotations", []):
            peak = peak_from_segmentation(ann.get("segmentation"))
            if peak is None:
                continue
            score = float(ann.get("score", 1.0))
            out[(seq, int(ann["metadata_frame_index"]), int(ann["category_id"]))].append((peak, score))
    return out


def load_avseld_csv_preds(csv_dir: Path, seq_filter: set[str] | None = None):
    out = defaultdict(list)
    for path in sorted(csv_dir.glob("*.csv")):
        seq = path.stem
        if seq_filter is not None and seq not in seq_filter:
            continue
        with path.open(newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 6:
                    continue
                try:
                    frame = int(float(row[0]))
                    cls = int(float(row[1]))
                    x, y, z = float(row[3]), float(row[4]), float(row[5])
                except ValueError:
                    continue
                out[(seq, frame, cls)].append((unit_to_azel(x, y, z), 1.0))
    return out


def _trim_predictions(pred_items, max_preds: int):
    if max_preds <= 0 or len(pred_items) <= max_preds:
        return [p for p, _ in pred_items]
    return [p for p, _ in sorted(pred_items, key=lambda x: -x[1])[:max_preds]]


def _greedy_match_angles(prs, gts):
    pairs = []
    for i, p in enumerate(prs):
        for j, g in enumerate(gts):
            pairs.append((angular_distance_deg(p, g), i, j))
    pairs.sort(key=lambda x: x[0])
    used_p, used_g, angles = set(), set(), []
    for angle, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        angles.append(angle)
        if len(used_g) == len(gts) or len(used_p) == len(prs):
            break
    return angles


def _to_frame_buckets(items):
    out = defaultdict(list)
    for (seq, frame, _cls), vals in items.items():
        out[(seq, frame)].extend(vals)
    return out


def evaluate_position(gt, pred, thresholds: list[float], max_preds_per_bucket: int, match_mode: str):
    if match_mode == "class_agnostic":
        gt = _to_frame_buckets(gt)
        pred = _to_frame_buckets(pred)
        num_classes = 1
    else:
        num_classes = len(CLASS_NAMES)

    cls_stats = {
        c: {"gt": 0, "pred": 0, "matched": 0, "angles": [], "hits": {t: 0 for t in thresholds}}
        for c in range(num_classes)
    }
    micro = {"gt": 0, "pred": 0, "matched": 0, "angles": [], "hits": {t: 0 for t in thresholds}}

    keys = sorted(set(gt) | set(pred))
    for key in keys:
        if match_mode == "class_agnostic":
            cls = 0
        else:
            seq, frame, cls = key
            if cls < 0 or cls >= len(CLASS_NAMES):
                continue
        gts = gt.get(key, [])
        raw_prs = pred.get(key, [])
        prs = _trim_predictions(raw_prs, max_preds_per_bucket)
        cls_stats[cls]["gt"] += len(gts)
        cls_stats[cls]["pred"] += len(prs)
        micro["gt"] += len(gts)
        micro["pred"] += len(prs)
        if not gts or not prs:
            continue
        for angle in _greedy_match_angles(prs, gts):
            cls_stats[cls]["matched"] += 1
            cls_stats[cls]["angles"].append(angle)
            micro["matched"] += 1
            micro["angles"].append(angle)
            for t in thresholds:
                if angle <= t:
                    cls_stats[cls]["hits"][t] += 1
                    micro["hits"][t] += 1

    def summarize(stats):
        gt_n = stats["gt"]
        pred_n = stats["pred"]
        angles = np.array(stats["angles"], dtype=np.float64)
        row = {
            "gt": gt_n,
            "pred": pred_n,
            "matched": stats["matched"],
            "mean_angle": float(np.mean(angles)) if len(angles) else float("nan"),
            "median_angle": float(np.median(angles)) if len(angles) else float("nan"),
            "pred_per_gt": float(pred_n / gt_n) if gt_n else float("nan"),
        }
        for t in thresholds:
            row[f"recall@{t:g}"] = float(stats["hits"][t] / gt_n) if gt_n else float("nan")
            row[f"precision@{t:g}"] = float(stats["hits"][t] / pred_n) if pred_n else float("nan")
        return row

    return summarize(micro), {c: summarize(v) for c, v in cls_stats.items()}


def write_summary(out_path: Path, name: str, micro: dict, per_class: dict, thresholds: list[float], match_mode: str):
    fields = ["system", "class_id", "class_name", "gt", "pred", "matched", "pred_per_gt", "mean_angle", "median_angle"]
    for t in thresholds:
        fields += [f"recall@{t:g}", f"precision@{t:g}"]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        row = {"system": name, "class_id": "micro", "class_name": "MICRO", **micro}
        writer.writerow(row)
        for c, vals in per_class.items():
            class_name = "ALL_CLASSES" if match_mode == "class_agnostic" else CLASS_NAMES[c]
            writer.writerow({"system": name, "class_id": c, "class_name": class_name, **vals})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-root", required=True)
    parser.add_argument("--av-csv-dir", required=True)
    parser.add_argument("--json-pred", action="append", default=[], help="NAME=DIR")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--thresholds", default="10,20,30")
    parser.add_argument("--max-preds-per-frame-class", type=int, default=20)
    parser.add_argument("--match-mode", choices=("class_agnostic", "class_aware"), default="class_agnostic")
    parser.add_argument("--num-seqs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260527)
    args = parser.parse_args()

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    av_dir = Path(args.av_csv_dir)
    seqs = sorted(p.stem for p in av_dir.glob("*.csv"))
    if args.num_seqs and args.num_seqs < len(seqs):
        rng = random.Random(args.seed)
        seqs = sorted(rng.sample(seqs, args.num_seqs))
        (out_dir / "sampled_sequences.txt").write_text("\n".join(seqs) + "\n")
    seq_filter = set(seqs)
    gt = load_gt(Path(args.labels_root), seqs)
    systems = [("av_seld", load_avseld_csv_preds(av_dir, seq_filter))]
    for spec in args.json_pred:
        name, dir_s = spec.split("=", 1)
        systems.append((name, load_json_preds(Path(dir_s), seq_filter)))

    summary_rows = []
    for name, pred in systems:
        micro, per_class = evaluate_position(gt, pred, thresholds, args.max_preds_per_frame_class, args.match_mode)
        write_summary(out_dir / f"{name}_position_summary.tsv", name, micro, per_class, thresholds, args.match_mode)
        summary_rows.append({"system": name, **micro})

    fields = ["system", "gt", "pred", "matched", "pred_per_gt", "mean_angle", "median_angle"]
    for t in thresholds:
        fields += [f"recall@{t:g}", f"precision@{t:g}"]
    with (out_dir / "position_compare_micro.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)
    print(out_dir / "position_compare_micro.tsv")


if __name__ == "__main__":
    main()
