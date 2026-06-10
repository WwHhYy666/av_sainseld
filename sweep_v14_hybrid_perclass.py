#!/usr/bin/env python3
"""Sweep conservative v12/v14 prediction hybrids.

This script only combines already-exported prediction JSONs and evaluates them
with the local author-updated evaluate.py. It does not use ground-truth labels
to alter predictions; labels are used only by the evaluator.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from hybridize_prediction_dirs import hybridize_prediction_dirs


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


def _metric(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    return float(value) if value is not None else float("nan")


def _class_map(metrics: dict[str, Any], name: str) -> float:
    entry = metrics.get("per_class", {}).get(name, {})
    value = entry.get("mAP")
    return float(value) if value is not None else float("nan")


def _fmt(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.9f}"


def _load_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate(
    *,
    python_bin: str,
    evaluator: Path,
    pred_dir: Path,
    gt_dir: Path,
    frames_base: Path,
    output_dir: Path,
    num_workers: int,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    worker_candidates = []
    for workers in (num_workers, min(num_workers, 2), 1):
        workers = max(1, int(workers))
        if workers not in worker_candidates:
            worker_candidates.append(workers)

    last_error: subprocess.CalledProcessError | None = None
    for workers in worker_candidates:
        cmd = [
            python_bin,
            str(evaluator),
            "--pred_dir",
            str(pred_dir),
            "--gt_dir",
            str(gt_dir),
            "--frames_base",
            str(frames_base),
            "--output_dir",
            str(output_dir),
            "--n_comp_seqs",
            "0",
            "--num_workers",
            str(workers),
        ]
        try:
            subprocess.run(cmd, check=True)
            return workers
        except subprocess.CalledProcessError as exc:
            last_error = exc
            print(
                f"[WARN] Evaluation failed for {pred_dir} with workers={workers}; "
                "retrying lower worker count if available.",
                flush=True,
            )
    assert last_error is not None
    raise last_error


def _write_per_class_compare(path: Path, v12: dict[str, Any], v14: dict[str, Any]) -> None:
    cols = [
        "class_id",
        "class_name",
        "gt",
        "v12_det",
        "v14_det",
        "v12_mAP",
        "v14_mAP",
        "delta_v14_minus_v12",
    ]
    lines = ["\t".join(cols)]
    for cid, name in enumerate(CLASS_NAMES):
        a = v12.get("per_class", {}).get(name, {})
        b = v14.get("per_class", {}).get(name, {})
        a_map = _class_map(v12, name)
        b_map = _class_map(v14, name)
        delta = b_map - a_map if not math.isnan(a_map) and not math.isnan(b_map) else float("nan")
        lines.append(
            "\t".join(
                [
                    str(cid),
                    name,
                    str(a.get("n_gt", "")),
                    str(a.get("n_det", "")),
                    str(b.get("n_det", "")),
                    _fmt(a_map),
                    _fmt(b_map),
                    _fmt(delta),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _variant_specs() -> list[dict[str, Any]]:
    # These are conservative, submission-format-safe prediction fusions.
    # Replacement variants test whether v14 should own a class. Add variants
    # test whether v14 proposals can improve recall without removing v12.
    return [
        {"name": "replace_water_cap1", "classes": {10}, "mode": "replace", "caps": {10: 1}},
        {"name": "replace_bell_cap1", "classes": {11}, "mode": "replace", "caps": {11: 1}},
        {"name": "replace_water_bell_cap1", "classes": {10, 11}, "mode": "replace", "caps": {10: 1, 11: 1}},
        {"name": "replace_music_cap1", "classes": {8}, "mode": "replace", "caps": {8: 1}},
        {"name": "replace_walk_cap1", "classes": {6}, "mode": "replace", "caps": {6: 1}},
        {"name": "replace_female_cap1", "classes": {0}, "mode": "replace", "caps": {0: 1}},
        {"name": "replace_male_cap1", "classes": {1}, "mode": "replace", "caps": {1: 1}},
        {"name": "replace_domestic_cap1", "classes": {5}, "mode": "replace", "caps": {5: 1}},
        {"name": "replace_instrument_cap1", "classes": {9}, "mode": "replace", "caps": {9: 1}},
        {"name": "add_water_cap1_thr00", "classes": {10}, "mode": "add", "caps": {10: 1}},
        {"name": "add_water_cap2_thr00", "classes": {10}, "mode": "add", "caps": {10: 2}},
        {
            "name": "add_water_cap1_thr35",
            "classes": {10},
            "mode": "add",
            "caps": {10: 1},
            "score_thr": {10: 0.35},
        },
        {"name": "add_bell_cap1_thr00", "classes": {11}, "mode": "add", "caps": {11: 1}},
        {
            "name": "add_bell_cap1_thr35",
            "classes": {11},
            "mode": "add",
            "caps": {11: 1},
            "score_thr": {11: 0.35},
        },
        {"name": "add_water_bell_cap1_thr00", "classes": {10, 11}, "mode": "add", "caps": {10: 1, 11: 1}},
        {
            "name": "add_water_bell_cap1_thr35",
            "classes": {10, 11},
            "mode": "add",
            "caps": {10: 1, 11: 1},
            "score_thr": {10: 0.35, 11: 0.35},
        },
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    root = Path(__file__).resolve().parent
    parser.add_argument("--out-dir", default=str(root / "experiments" / "v14_hybrid_perclass_sweep_20260605"))
    parser.add_argument(
        "--v12-pred-dir",
        default=str(root / "experiments" / "official_eval_v12_guarded_best_full_20260605_parallel_g13" / "merged_preds"),
    )
    parser.add_argument(
        "--v14-pred-dir",
        default=str(root / "experiments" / "official_eval_v14_weakclass_full_20260605_094411_g6" / "raw" / "merged_preds"),
    )
    parser.add_argument(
        "--v12-metrics",
        default=str(root / "experiments" / "official_eval_v12_guarded_best_full_20260605_parallel_g13" / "eval_test_hull" / "metrics.json"),
    )
    parser.add_argument(
        "--v14-metrics",
        default=str(root / "experiments" / "official_eval_v14_weakclass_full_20260605_094411_g6" / "raw" / "eval_test_hull" / "metrics.json"),
    )
    parser.add_argument("--gt-dir", default="/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426/labels_dev")
    parser.add_argument("--frames-base", default="/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426/frames_dev")
    parser.add_argument("--python-bin", default="/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023/bin/python")
    parser.add_argument("--evaluator", default=str(root / "evaluate.py"))
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Run only first N variants; 0 means all.")
    parser.add_argument(
        "--variants",
        default="",
        help="Comma-separated variant names to run. Empty means all variants after applying --limit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v12_metrics = _load_metrics(Path(args.v12_metrics))
    v14_metrics = _load_metrics(Path(args.v14_metrics))
    _write_per_class_compare(out_dir / "per_class_v12_vs_v14.tsv", v12_metrics, v14_metrics)

    specs = _variant_specs()
    if args.variants.strip():
        wanted = {item.strip() for item in args.variants.split(",") if item.strip()}
        specs = [spec for spec in specs if spec["name"] in wanted]
        missing = sorted(wanted - {spec["name"] for spec in specs})
        if missing:
            raise ValueError(f"Unknown variant name(s): {', '.join(missing)}")
    if args.limit > 0:
        specs = specs[: args.limit]

    rows = []
    base_macro = _metric(v12_metrics, "macro_mAP")
    base_micro = _metric(v12_metrics, "micro_mAP")
    for name, metrics, pred_dir in [
        ("v12_base", v12_metrics, Path(args.v12_pred_dir)),
        ("v14_raw", v14_metrics, Path(args.v14_pred_dir)),
    ]:
        rows.append(
            {
                "name": name,
                "mode": "source",
                "classes": "",
                "caps": "",
                "score_thr": "",
                "macro_mAP": _metric(metrics, "macro_mAP"),
                "micro_mAP": _metric(metrics, "micro_mAP"),
                "macro_AP50": _metric(metrics, "macro_AP50"),
                "macro_AP75": _metric(metrics, "macro_AP75"),
                "water_mAP": _class_map(metrics, "Water tap"),
                "bell_mAP": _class_map(metrics, "Bell"),
                "music_mAP": _class_map(metrics, "Music"),
                "delta_macro_vs_v12": _metric(metrics, "macro_mAP") - base_macro,
                "delta_micro_vs_v12": _metric(metrics, "micro_mAP") - base_micro,
                "pred_dir": str(pred_dir),
                "metrics_json": str(Path(args.v12_metrics) if name == "v12_base" else Path(args.v14_metrics)),
                "status": "ok",
                "eval_workers": "",
            }
        )

    for spec in specs:
        variant_dir = out_dir / spec["name"]
        pred_dir = variant_dir / "inference_outputs"
        eval_dir = variant_dir / "eval_test_hull"
        metrics_path = eval_dir / "metrics.json"

        status = "ok"
        eval_workers = ""
        if not metrics_path.is_file():
            summary = hybridize_prediction_dirs(
                base_pred_dir=args.v12_pred_dir,
                weak_pred_dir=args.v14_pred_dir,
                out_pred_dir=pred_dir,
                classes=spec["classes"],
                mode=spec["mode"],
                score_thr_by_class=spec.get("score_thr", {}),
                per_frame_class_cap=spec.get("caps", {}),
                global_frame_cap=spec.get("global_frame_cap"),
            )
            variant_dir.mkdir(parents=True, exist_ok=True)
            (variant_dir / "hybrid_prediction_summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            try:
                eval_workers = str(
                    _evaluate(
                        python_bin=args.python_bin,
                        evaluator=Path(args.evaluator),
                        pred_dir=pred_dir,
                        gt_dir=Path(args.gt_dir),
                        frames_base=Path(args.frames_base),
                        output_dir=eval_dir,
                        num_workers=args.num_workers,
                    )
                )
            except subprocess.CalledProcessError as exc:
                status = f"eval_failed:{exc.returncode}"
                (variant_dir / "eval_error.txt").write_text(str(exc) + "\n", encoding="utf-8")

        if not metrics_path.is_file():
            rows.append(
                {
                    "name": spec["name"],
                    "mode": spec["mode"],
                    "classes": ",".join(str(c) for c in sorted(spec["classes"])),
                    "caps": ",".join(f"{k}:{v}" for k, v in sorted(spec.get("caps", {}).items())),
                    "score_thr": ",".join(f"{k}:{v}" for k, v in sorted(spec.get("score_thr", {}).items())),
                    "macro_mAP": float("nan"),
                    "micro_mAP": float("nan"),
                    "macro_AP50": float("nan"),
                    "macro_AP75": float("nan"),
                    "water_mAP": float("nan"),
                    "bell_mAP": float("nan"),
                    "music_mAP": float("nan"),
                    "delta_macro_vs_v12": float("nan"),
                    "delta_micro_vs_v12": float("nan"),
                    "pred_dir": str(pred_dir),
                    "metrics_json": str(metrics_path),
                    "status": status,
                    "eval_workers": eval_workers,
                }
            )
            rows.sort(key=lambda row: (float("-inf") if math.isnan(row["macro_mAP"]) else row["macro_mAP"], row["micro_mAP"]), reverse=True)
            _write_summary(out_dir / "summary.tsv", rows)
            print(f"[FAIL] {spec['name']} status={status}", flush=True)
            continue

        metrics = _load_metrics(metrics_path)
        rows.append(
            {
                "name": spec["name"],
                "mode": spec["mode"],
                "classes": ",".join(str(c) for c in sorted(spec["classes"])),
                "caps": ",".join(f"{k}:{v}" for k, v in sorted(spec.get("caps", {}).items())),
                "score_thr": ",".join(f"{k}:{v}" for k, v in sorted(spec.get("score_thr", {}).items())),
                "macro_mAP": _metric(metrics, "macro_mAP"),
                "micro_mAP": _metric(metrics, "micro_mAP"),
                "macro_AP50": _metric(metrics, "macro_AP50"),
                "macro_AP75": _metric(metrics, "macro_AP75"),
                "water_mAP": _class_map(metrics, "Water tap"),
                "bell_mAP": _class_map(metrics, "Bell"),
                "music_mAP": _class_map(metrics, "Music"),
                "delta_macro_vs_v12": _metric(metrics, "macro_mAP") - base_macro,
                "delta_micro_vs_v12": _metric(metrics, "micro_mAP") - base_micro,
                "pred_dir": str(pred_dir),
                "metrics_json": str(metrics_path),
                "status": "ok",
                "eval_workers": eval_workers,
            }
        )

        rows.sort(key=lambda row: (row["macro_mAP"], row["micro_mAP"]), reverse=True)
        _write_summary(out_dir / "summary.tsv", rows)
        print(f"[DONE] {spec['name']} macro={_metric(metrics, 'macro_mAP'):.6f} micro={_metric(metrics, 'micro_mAP'):.6f}", flush=True)

    _write_summary(out_dir / "summary.tsv", sorted(rows, key=lambda row: (row["macro_mAP"], row["micro_mAP"]), reverse=True))
    print(f"[SUMMARY] {out_dir / 'summary.tsv'}", flush=True)
    return 0


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    cols = [
        "name",
        "mode",
        "classes",
        "caps",
        "score_thr",
        "macro_mAP",
        "micro_mAP",
        "macro_AP50",
        "macro_AP75",
        "water_mAP",
        "bell_mAP",
        "music_mAP",
        "delta_macro_vs_v12",
        "delta_micro_vs_v12",
        "pred_dir",
        "metrics_json",
        "status",
        "eval_workers",
    ]
    lines = ["\t".join(cols)]
    for row in rows:
        vals = []
        for col in cols:
            value = row.get(col, "")
            if isinstance(value, float):
                vals.append(_fmt(value))
            else:
                vals.append(str(value))
        lines.append("\t".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
