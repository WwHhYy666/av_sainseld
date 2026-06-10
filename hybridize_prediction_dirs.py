#!/usr/bin/env python3
"""Hybridize two DCASE inference prediction directories.

The main use case is conservative weak-class rescue: keep a stable base
prediction directory, and replace or add only selected classes from a second
prediction directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


CLASS_NAME_TO_ID = {
    "Female speech": 0,
    "Male speech": 1,
    "Clapping": 2,
    "Telephone": 3,
    "Laughter": 4,
    "Domestic sounds": 5,
    "Walk / footsteps": 6,
    "Walk/footsteps": 6,
    "Door open/close": 7,
    "Music": 8,
    "Musical instrument": 9,
    "Musical instr.": 9,
    "Water tap": 10,
    "Water tap/shower": 10,
    "Bell": 11,
    "Knock": 12,
}


def parse_class_set(raw: str) -> set[int]:
    out: set[int] = set()
    for item in raw.split(","):
        key = item.strip()
        if not key:
            continue
        out.add(_class_id(key))
    return out


def parse_class_float_map(raw: str) -> dict[int, float]:
    if not raw.strip():
        return {}
    return {cid: float(value) for cid, value in _parse_class_value_map(raw).items()}


def parse_class_int_map(raw: str) -> dict[int, int]:
    if not raw.strip():
        return {}
    return {cid: int(value) for cid, value in _parse_class_value_map(raw).items()}


def _parse_class_value_map(raw: str) -> dict[int, str]:
    parsed: dict[int, str] = {}
    for chunk in raw.split(","):
        item = chunk.strip()
        if not item:
            continue
        if ":" in item:
            key, value = item.split(":", 1)
        elif "=" in item:
            key, value = item.split("=", 1)
        else:
            raise ValueError(f"Invalid class map entry {item!r}; use key:value.")
        parsed[_class_id(key.strip())] = value.strip()
    return parsed


def _class_id(key: str) -> int:
    if key in CLASS_NAME_TO_ID:
        return CLASS_NAME_TO_ID[key]
    cid = int(key)
    if not 0 <= cid <= 12:
        raise ValueError(f"class id must be in [0, 12], got {cid}")
    return cid


def _load_annotations(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        annotations = data.get("annotations", [])
    else:
        annotations = data
    if not isinstance(annotations, list):
        raise ValueError(f"Bad prediction JSON: {path}")
    return [dict(item) for item in annotations]


def _frame_id(ann: dict) -> int:
    return int(ann.get("metadata_frame_index", ann.get("frame_id", -1)))


def _score(ann: dict) -> float:
    try:
        return float(ann.get("score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _ordered_annotations(annotations: Iterable[dict]) -> list[dict]:
    return sorted(
        annotations,
        key=lambda ann: (
            _frame_id(ann),
            int(ann.get("category_id", -1)),
            -_score(ann),
            int(ann.get("instance_id", 0)),
        ),
    )


def _apply_caps(
    annotations: list[dict],
    *,
    per_frame_class_cap: dict[int, int],
    global_frame_cap: int | None,
) -> list[dict]:
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for ann in annotations:
        by_frame[_frame_id(ann)].append(ann)

    kept: list[dict] = []
    for frame in sorted(by_frame):
        by_class: dict[int, list[dict]] = defaultdict(list)
        for ann in by_frame[frame]:
            by_class[int(ann.get("category_id", -1))].append(ann)

        frame_kept: list[dict] = []
        for cid in sorted(by_class):
            class_anns = sorted(by_class[cid], key=_score, reverse=True)
            cap = per_frame_class_cap.get(cid)
            if cap is not None:
                if cap <= 0:
                    class_anns = []
                else:
                    class_anns = class_anns[:cap]
            frame_kept.extend(class_anns)

        frame_kept.sort(key=_score, reverse=True)
        if global_frame_cap is not None:
            frame_kept = frame_kept[:max(0, int(global_frame_cap))]
        kept.extend(frame_kept)
    return _ordered_annotations(kept)


def hybridize_prediction_dirs(
    *,
    base_pred_dir: str | Path,
    weak_pred_dir: str | Path,
    out_pred_dir: str | Path,
    classes: set[int],
    mode: str = "replace",
    score_thr_by_class: dict[int, float] | None = None,
    per_frame_class_cap: dict[int, int] | None = None,
    global_frame_cap: int | None = None,
) -> dict:
    if mode not in {"replace", "add"}:
        raise ValueError("mode must be 'replace' or 'add'")
    score_thr_by_class = score_thr_by_class or {}
    per_frame_class_cap = per_frame_class_cap or {}

    base_dir = Path(base_pred_dir)
    weak_dir = Path(weak_pred_dir)
    out_dir = Path(out_pred_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    totals = Counter()
    class_counts = Counter()
    for base_path in sorted(base_dir.glob("*_inference.json")):
        weak_path = weak_dir / base_path.name
        if not weak_path.is_file():
            raise FileNotFoundError(f"Weak prediction file missing: {weak_path}")

        base_annotations = _load_annotations(base_path)
        weak_annotations = _load_annotations(weak_path)
        totals["input_base_annotations"] += len(base_annotations)
        totals["input_weak_annotations"] += len(weak_annotations)

        merged: list[dict] = []
        for ann in base_annotations:
            cid = int(ann.get("category_id", -1))
            if mode == "replace" and cid in classes:
                totals["dropped_base_selected"] += 1
                continue
            merged.append(ann)

        for ann in weak_annotations:
            cid = int(ann.get("category_id", -1))
            if cid not in classes:
                continue
            if _score(ann) < float(score_thr_by_class.get(cid, 0.0)):
                totals["dropped_weak_score"] += 1
                continue
            merged.append(ann)
            totals["added_weak_selected"] += 1

        kept = _apply_caps(
            merged,
            per_frame_class_cap=per_frame_class_cap,
            global_frame_cap=global_frame_cap,
        )
        totals["output_annotations"] += len(kept)
        for ann in kept:
            class_counts[str(int(ann.get("category_id", -1)))] += 1
        (out_dir / base_path.name).write_text(
            json.dumps({"annotations": kept}, separators=(",", ":")),
            encoding="utf-8",
        )

    summary = {
        "base_pred_dir": str(base_dir),
        "weak_pred_dir": str(weak_dir),
        "out_pred_dir": str(out_dir),
        "classes": sorted(classes),
        "mode": mode,
        "score_thr_by_class": {str(k): v for k, v in sorted(score_thr_by_class.items())},
        "per_frame_class_cap": {str(k): v for k, v in sorted(per_frame_class_cap.items())},
        "global_frame_cap": global_frame_cap,
        "num_files": len(list(out_dir.glob("*_inference.json"))),
        "class_counts": dict(sorted(class_counts.items(), key=lambda item: int(item[0]))),
    }
    summary.update({key: int(value) for key, value in sorted(totals.items())})
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-pred-dir", required=True)
    parser.add_argument("--weak-pred-dir", required=True)
    parser.add_argument("--out-dir", required=True, help="Experiment output dir; writes inference_outputs inside it.")
    parser.add_argument("--classes", default="10,11")
    parser.add_argument("--mode", choices=("replace", "add"), default="replace")
    parser.add_argument("--score-thr-by-class", default="")
    parser.add_argument("--per-frame-class-cap", default="")
    parser.add_argument("--global-frame-cap", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_exp = Path(args.out_dir)
    out_pred_dir = out_exp / "inference_outputs"
    out_exp.mkdir(parents=True, exist_ok=True)
    summary = hybridize_prediction_dirs(
        base_pred_dir=args.base_pred_dir,
        weak_pred_dir=args.weak_pred_dir,
        out_pred_dir=out_pred_dir,
        classes=parse_class_set(args.classes),
        mode=args.mode,
        score_thr_by_class=parse_class_float_map(args.score_thr_by_class),
        per_frame_class_cap=parse_class_int_map(args.per_frame_class_cap),
        global_frame_cap=args.global_frame_cap,
    )
    summary_path = out_exp / "hybrid_prediction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
