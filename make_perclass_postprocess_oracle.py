#!/usr/bin/env python3
"""Build a per-class oracle composite from existing prediction sweeps.

This is a diagnostic post-processing upper bound.  It chooses, for each event
class, the already-exported prediction directory whose eval/metrics.json has
the best per-class mAP, then merges annotations of that class into one
prediction directory and evaluates it.

It does not re-run neural inference and it does not change checkpoints.  Since
the class source is selected using dev-test metrics, treat the result as an
oracle / direction-finding experiment rather than a clean challenge submission.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def _load_eval():
    spec = importlib.util.spec_from_file_location(
        "evaluate_for_perclass_oracle", SCRIPT_DIR / "evaluate.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = _load_eval()
CLASS_NAMES = list(EV.CLASS_NAMES)
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def _safe_float(value, default=None):
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def discover_candidates(roots: list[Path]) -> list[dict]:
    candidates = []
    for root in roots:
        for metrics_path in sorted(root.glob("*/eval/metrics.json")):
            variant_dir = metrics_path.parent.parent
            pred_dir = variant_dir / "preds"
            if not pred_dir.is_dir():
                continue
            with metrics_path.open("r", encoding="utf-8") as fh:
                metrics = json.load(fh)
            candidates.append(
                {
                    "root": str(root),
                    "variant": variant_dir.name,
                    "pred_dir": str(pred_dir),
                    "metrics_path": str(metrics_path),
                    "metrics": metrics,
                }
            )
    return candidates


def choose_per_class(candidates: list[dict]) -> dict[int, dict]:
    selected = {}
    for cid, name in enumerate(CLASS_NAMES):
        best = None
        best_score = -1.0
        for cand in candidates:
            pc = cand["metrics"].get("per_class", {}).get(name, {})
            score = _safe_float(pc.get("mAP"), None)
            if score is None:
                continue
            if score > best_score:
                best_score = score
                best = {
                    "class_id": cid,
                    "class_name": name,
                    "mAP": score,
                    "AP50": _safe_float(pc.get("AP50"), None),
                    "AP75": _safe_float(pc.get("AP75"), None),
                    "pearson_r": _safe_float(pc.get("pearson_r"), None),
                    "n_gt": pc.get("n_gt"),
                    "n_det": pc.get("n_det"),
                    "variant": cand["variant"],
                    "pred_dir": cand["pred_dir"],
                    "metrics_path": cand["metrics_path"],
                }
        if best is not None:
            selected[cid] = best
    return selected


def _load_annotations(pred_path: Path) -> list[dict]:
    if not pred_path.exists():
        return []
    with pred_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return list(data.get("annotations", []))


def _dump_compact(path: Path, annotations: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump({"annotations": annotations}, fh, separators=(",", ":"))


def build_composite(selected: dict[int, dict], out_pred_dir: Path) -> dict:
    if out_pred_dir.exists():
        shutil.rmtree(out_pred_dir)
    out_pred_dir.mkdir(parents=True, exist_ok=True)

    pred_dirs = sorted({Path(info["pred_dir"]) for info in selected.values()})
    seq_names = set()
    for pred_dir in pred_dirs:
        seq_names.update(p.name for p in pred_dir.glob("*_inference.json"))

    counts = Counter()
    per_class_counts = Counter()
    for seq_file in sorted(seq_names):
        merged = []
        cache = {}
        for cid, info in sorted(selected.items()):
            pred_dir = Path(info["pred_dir"])
            if pred_dir not in cache:
                cache[pred_dir] = _load_annotations(pred_dir / seq_file)
            class_anns = [
                ann for ann in cache[pred_dir]
                if int(ann.get("category_id", -1)) == int(cid)
            ]
            merged.extend(class_anns)
            per_class_counts[cid] += len(class_anns)
        merged.sort(
            key=lambda ann: (
                int(ann.get("metadata_frame_index", 0)),
                int(ann.get("category_id", -1)),
                -float(ann.get("score", 0.0)),
                int(ann.get("instance_id", 0)),
            )
        )
        _dump_compact(out_pred_dir / seq_file, merged)
        counts["files"] += 1
        counts["annotations"] += len(merged)
        counts["json_bytes"] += (out_pred_dir / seq_file).stat().st_size

    return {
        "files": int(counts["files"]),
        "annotations": int(counts["annotations"]),
        "json_mb": float(counts["json_bytes"]) / 1024.0 / 1024.0,
        "per_class_annotations": {
            CLASS_NAMES[cid]: int(n) for cid, n in sorted(per_class_counts.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", required=True, help="Sweep model roots.")
    parser.add_argument("--out-dir", required=True, help="Output experiment directory.")
    parser.add_argument("--quiet-eval", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    roots = [Path(p).resolve() for p in args.roots]
    out_dir = Path(args.out_dir).resolve()
    pred_dir = out_dir / "preds"
    eval_dir = out_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = discover_candidates(roots)
    if not candidates:
        raise RuntimeError(f"No candidates found under: {roots}")
    selected = choose_per_class(candidates)
    build_info = build_composite(selected, pred_dir)

    eval_log = out_dir / "evaluate.log"
    if args.quiet_eval:
        with eval_log.open("w", encoding="utf-8") as log_fh:
            with contextlib.redirect_stdout(log_fh):
                metrics = EV.evaluate_prediction_dir(
                    pred_dir=str(pred_dir),
                    output_dir=str(eval_dir),
                )
    else:
        metrics = EV.evaluate_prediction_dir(pred_dir=str(pred_dir), output_dir=str(eval_dir))

    summary = {
        "roots": [str(p) for p in roots],
        "out_dir": str(out_dir),
        "pred_dir": str(pred_dir),
        "eval_dir": str(eval_dir),
        "n_candidates": len(candidates),
        "selected_per_class": {
            CLASS_NAMES[cid]: info for cid, info in sorted(selected.items())
        },
        "build": build_info,
        "metrics": metrics,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps({
        "n_candidates": len(candidates),
        "macro_mAP": metrics.get("macro_mAP"),
        "macro_AP50": metrics.get("macro_AP50"),
        "macro_AP75": metrics.get("macro_AP75"),
        "micro_mAP": metrics.get("micro_mAP"),
        "micro_AP50": metrics.get("micro_AP50"),
        "micro_AP75": metrics.get("micro_AP75"),
        "macro_pearson_r": metrics.get("macro_pearson_r"),
        "json_mb": build_info.get("json_mb"),
        "pred_dir": str(pred_dir),
        "summary": str(out_dir / "summary.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
