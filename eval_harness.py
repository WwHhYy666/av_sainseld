#!/usr/bin/env python3
"""Author evaluation audit harness for prediction directories."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


SUMMARY_COLUMNS = [
    "protocol",
    "name",
    "status",
    "macro_mAP",
    "macro_AP50",
    "macro_AP75",
    "micro_mAP",
    "micro_AP50",
    "micro_AP75",
    "macro_pearson_r",
    "micro_pearson_r",
    "num_files",
    "num_annotations",
    "json_mb",
    "non_inference_json_files",
    "schema_errors",
    "oversize_files",
    "constant_scores",
    "pred_dir",
]


def _empty_stats() -> Dict[str, Any]:
    return {
        "num_files": 0,
        "num_annotations": 0,
        "total_json_mb": 0.0,
        "non_inference_json_files": 0,
        "ignored_json_files": [],
        "schema_errors": 0,
        "oversize_files": 0,
        "constant_scores": False,
        "error_counts": {},
        "class_counts": {},
        "score_min": None,
        "score_max": None,
        "score_mean": None,
        "score_median": None,
    }


def _add_error(stats: Dict[str, Any], key: str, n: int = 1) -> None:
    stats["schema_errors"] += n
    counts = stats["error_counts"]
    counts[key] = counts.get(key, 0) + n


def _finite_float(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return score


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _iter_points(segmentation: Any) -> Iterable[Any]:
    if not isinstance(segmentation, list) or not segmentation:
        return []
    points: List[Any] = []
    for poly in segmentation:
        if isinstance(poly, list):
            points.extend(poly)
        else:
            points.append(poly)
    return points


def _validate_annotation(ann: Any, stats: Dict[str, Any], scores: List[float]) -> None:
    if not isinstance(ann, dict):
        _add_error(stats, "bad_annotation")
        return

    category_id = ann.get("category_id")
    if not (
        isinstance(category_id, int)
        and not isinstance(category_id, bool)
        and 0 <= category_id <= 12
    ):
        _add_error(stats, "bad_category_id")
    else:
        key = str(category_id)
        stats["class_counts"][key] = stats["class_counts"].get(key, 0) + 1

    if "score" not in ann:
        _add_error(stats, "missing_score")
    else:
        score = _finite_float(ann.get("score"))
        if score is None:
            _add_error(stats, "bad_score")
        else:
            scores.append(score)

    frame_id = ann.get("metadata_frame_index", ann.get("frame_id"))
    if not _is_nonnegative_int(frame_id):
        _add_error(stats, "bad_frame_id")

    segmentation = ann.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        _add_error(stats, "bad_segmentation")
        return

    for point in _iter_points(segmentation):
        if not isinstance(point, list) or len(point) != 3:
            _add_error(stats, "bad_point")
            continue
        x, y, intensity = (_finite_float(point[0]), _finite_float(point[1]), _finite_float(point[2]))
        if x is None or not (0.0 <= x <= 360.0):
            _add_error(stats, "bad_x")
        if y is None or not (0.0 <= y <= 180.0):
            _add_error(stats, "bad_y")
        if intensity is None or not (0.0 <= intensity <= 1.0):
            _add_error(stats, "bad_intensity")


def collect_prediction_stats(pred_dir: str | Path, max_json_mb: float = 20.0) -> Dict[str, Any]:
    """Collect lightweight schema and score statistics for *_inference.json files."""

    root = Path(pred_dir)
    stats = _empty_stats()
    scores: List[float] = []

    if not root.is_dir():
        _add_error(stats, "missing_pred_dir")
        return stats

    max_bytes = float(max_json_mb) * 1024.0 * 1024.0
    prediction_files = sorted(root.glob("*_inference.json"))
    prediction_file_names = {path.name for path in prediction_files}
    ignored_json_files = [
        path.name
        for path in sorted(root.glob("*.json"))
        if not path.name.startswith(".") and path.name not in prediction_file_names
    ]
    stats["ignored_json_files"] = ignored_json_files
    stats["non_inference_json_files"] = len(ignored_json_files)
    if ignored_json_files:
        _add_error(stats, "ignored_non_inference_json", len(ignored_json_files))

    for path in prediction_files:
        stats["num_files"] += 1
        try:
            size = path.stat().st_size
        except OSError:
            _add_error(stats, "stat_error")
            continue
        stats["total_json_mb"] += size / (1024.0 * 1024.0)
        if size > max_bytes:
            stats["oversize_files"] += 1
            _add_error(stats, "oversize_file")

        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            _add_error(stats, "bad_json")
            continue

        annotations = data.get("annotations") if isinstance(data, dict) else None
        if not isinstance(annotations, list):
            _add_error(stats, "bad_annotations")
            continue
        stats["num_annotations"] += len(annotations)
        for ann in annotations:
            _validate_annotation(ann, stats, scores)

    stats["total_json_mb"] = round(stats["total_json_mb"], 6)
    stats["class_counts"] = dict(sorted(stats["class_counts"].items(), key=lambda kv: int(kv[0])))
    stats["error_counts"] = dict(sorted(stats["error_counts"].items()))
    if scores:
        stats["score_min"] = min(scores)
        stats["score_max"] = max(scores)
        stats["score_mean"] = statistics.fmean(scores)
        stats["score_median"] = statistics.median(scores)
        stats["constant_scores"] = len(scores) > 1 and min(scores) == max(scores)
    return stats


def write_tsv(path: str | Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join("" if row.get(col) is None else str(row.get(col)) for col in columns))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_registry(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = data.get("entries") or data.get("runs") or data.get("predictions")
        if entries is None:
            entries = [
                {"name": key, **value} if isinstance(value, dict) else {"name": key, "pred_dir": value}
                for key, value in data.items()
            ]
    else:
        raise ValueError("registry must be a JSON object or array")
    if not isinstance(entries, list):
        raise ValueError("registry entries must be a list")
    normalised = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            entry = {"pred_dir": entry}
        entry = dict(entry)
        entry.setdefault("name", f"entry_{i:03d}")
        entry.setdefault("protocol", entry.get("label", "fair"))
        entry.setdefault("pred_dir", entry.get("path") or entry.get("prediction_dir"))
        normalised.append(entry)
    return normalised


def _status_for(protocol: str, pred_dir: Any, stats: Mapping[str, Any]) -> str:
    if not pred_dir or stats.get("error_counts", {}).get("missing_pred_dir"):
        return "missing_pred_dir"
    if stats.get("num_files", 0) == 0:
        return "empty_pred_dir"
    if stats.get("schema_errors", 0):
        return "schema_warning"
    if protocol in {"fair", "diagnostic-oracle", "final-style"}:
        return "ok"
    return "ok"


def load_evaluator(evaluator_path: str | Path):
    path = Path(evaluator_path).resolve()
    path_parent = str(path.parent)
    if path_parent not in sys.path:
        sys.path.insert(0, path_parent)

    module_name = path.stem
    existing = sys.modules.get(module_name)
    existing_path = Path(getattr(existing, "__file__", "")).resolve() if existing else None
    if existing is not None and existing_path != path:
        digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
        module_name = f"eval_harness_author_evaluate_{digest}"

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import evaluator from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    evaluator = getattr(module, "evaluate_prediction_dir", None)
    if evaluator is None:
        raise RuntimeError(f"Evaluator does not define evaluate_prediction_dir: {path}")
    return evaluator


def _safe_metric(metrics: Mapping[str, Any], key: str) -> Any:
    value = metrics.get(key)
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def _run_registry(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluate_prediction_dir = load_evaluator(args.evaluator)
    entries = _load_registry(args.registry)
    rows: List[Dict[str, Any]] = []

    for entry in entries:
        name = str(entry.get("name"))
        protocol = str(entry.get("protocol") or "fair")
        pred_dir = entry.get("pred_dir")
        entry_dir = out_dir / name
        entry_dir.mkdir(parents=True, exist_ok=True)

        stats = collect_prediction_stats(pred_dir or "", max_json_mb=args.max_json_mb)
        (entry_dir / "pred_stats.json").write_text(
            json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        status = _status_for(protocol, pred_dir, stats)
        metrics: Dict[str, Any] = {}
        if status not in {"missing_pred_dir", "empty_pred_dir"}:
            try:
                metrics = evaluate_prediction_dir(
                    pred_dir=str(pred_dir),
                    gt_dir=args.gt_dir,
                    frames_base=args.frames_base,
                    output_dir=str(entry_dir / "eval"),
                    n_comp_seqs=0,
                    num_workers=args.num_workers,
                )
            except SystemExit as exc:
                status = "eval_error"
                error_text = f"{type(exc).__name__}: {exc}"
                (entry_dir / "eval_error.txt").write_text(error_text + "\n", encoding="utf-8")
            except Exception as exc:
                status = "eval_error"
                error_text = f"{type(exc).__name__}: {exc}"
                (entry_dir / "eval_error.txt").write_text(error_text + "\n", encoding="utf-8")

        row = {
            "protocol": protocol,
            "name": name,
            "status": status,
            "pred_dir": pred_dir or "",
            "num_files": stats["num_files"],
            "num_annotations": stats["num_annotations"],
            "json_mb": stats["total_json_mb"],
            "non_inference_json_files": stats["non_inference_json_files"],
            "schema_errors": stats["schema_errors"],
            "oversize_files": stats["oversize_files"],
            "constant_scores": stats["constant_scores"],
        }
        for key in SUMMARY_COLUMNS:
            if key not in row:
                row[key] = _safe_metric(metrics, key)
        rows.append(row)

    write_tsv(out_dir / "summary.tsv", rows, SUMMARY_COLUMNS)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "registry": str(args.registry),
                "out_dir": str(args.out_dir),
                "gt_dir": str(args.gt_dir),
                "frames_base": str(args.frames_base),
                "evaluator": str(args.evaluator),
                "num_workers": args.num_workers,
                "max_json_mb": args.max_json_mb,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_report(out_dir / "report.md", rows)
    return 0


def _md_cell(value: Any) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")


def _write_report(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    lines = ["# Author Evaluation Audit", ""]
    lines.append(
        "| protocol | name | status | macro_mAP | annotations | json_mb | sidecar_json | schema_errors | pred_dir |"
    )
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        lines.append(
            "| {protocol} | {name} | {status} | {macro_mAP} | {num_annotations} | {json_mb} | {non_inference_json_files} | {schema_errors} | {pred_dir} |".format(
                protocol=_md_cell(row.get("protocol", "")),
                name=_md_cell(row.get("name", "")),
                status=_md_cell(row.get("status", "")),
                macro_mAP=_md_cell(row.get("macro_mAP", "")),
                num_annotations=row.get("num_annotations", ""),
                json_mb=row.get("json_mb", ""),
                non_inference_json_files=row.get("non_inference_json_files", ""),
                schema_errors=row.get("schema_errors", ""),
                pred_dir=_md_cell(row.get("pred_dir", "")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit and run author evaluator over registry entries.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--frames_base", required=True)
    parser.add_argument("--evaluator", default="evaluate.py")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--max_json_mb", type=float, default=20.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    return _run_registry(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
