#!/usr/bin/env python3
"""Summarise recent AV-SELD experiments without touching training jobs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


LOSS_RE = re.compile(r"(Tot|mask|energy_|fmap|dist|obj|rpn_reg|cls|box_reg|mask_bc|mask_fo|mask_tv|fmap_io|fmap_bc)=([0-9.]+)")
EPOCH_RE = re.compile(r"Epoch\s+(\d+)/(\d+)\s+\[(Train|Val)\]")


def parse_tail_losses(log_path: Path, max_lines: int = 20000) -> dict:
    if not log_path.is_file():
        return {}
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()[-max_lines:]

    values: dict[str, list[float]] = {}
    latest_epoch = ""
    latest_phase = ""
    for line in lines:
        clean = line.replace("\r", "\n")
        for part in clean.splitlines():
            m_epoch = EPOCH_RE.search(part)
            if m_epoch:
                latest_epoch = f"{m_epoch.group(1)}/{m_epoch.group(2)}"
                latest_phase = m_epoch.group(3).lower()
            for key, raw in LOSS_RE.findall(part):
                values.setdefault(key, []).append(float(raw))

    out = {
        "latest_epoch": latest_epoch,
        "latest_phase": latest_phase,
    }
    for key, vals in values.items():
        if not vals:
            continue
        first = vals[: min(500, len(vals))]
        last = vals[-min(500, len(vals)) :]
        out[f"{key}_first_mean"] = sum(first) / len(first)
        out[f"{key}_last_mean"] = sum(last) / len(last)
        out[f"{key}_last"] = vals[-1]
    return out


def load_metrics(exp_dir: Path) -> dict:
    candidates = [
        exp_dir / "best_devtest_metrics.json",
        exp_dir / "metrics.json",
        exp_dir / "eval_summary.json",
    ]
    for path in candidates:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


def read_official_summary(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if not lines:
        return rows
    header = lines[0].split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        rows.append({h: cols[i] if i < len(cols) else "" for i, h in enumerate(header)})
    return rows


def fmt_float(value, ndigits=6):
    if value in ("", None):
        return ""
    try:
        return f"{float(value):.{ndigits}f}"
    except Exception:
        return str(value)


def summarize_experiment(exp_dir: Path) -> dict:
    losses = parse_tail_losses(exp_dir / "train.log")
    metrics = load_metrics(exp_dir)
    return {
        "name": exp_dir.name,
        "path": str(exp_dir),
        "latest_epoch": losses.get("latest_epoch", ""),
        "phase": losses.get("latest_phase", ""),
        "tot_first": fmt_float(losses.get("Tot_first_mean"), 4),
        "tot_last": fmt_float(losses.get("Tot_last_mean"), 4),
        "mask_first": fmt_float(losses.get("mask_first_mean"), 4),
        "mask_last": fmt_float(losses.get("mask_last_mean"), 4),
        "energy_first": fmt_float(losses.get("energy__first_mean"), 4),
        "energy_last": fmt_float(losses.get("energy__last_mean"), 4),
        "cls_first": fmt_float(losses.get("cls_first_mean"), 4),
        "cls_last": fmt_float(losses.get("cls_last_mean"), 4),
        "best_macro_mAP": fmt_float(
            metrics.get("macro_mAP")
            or metrics.get("macro_map")
            or metrics.get("best_macro_mAP")
            or metrics.get("best_macro_map"),
            8,
        ),
        "best_metric_file": "best_devtest_metrics.json" if (exp_dir / "best_devtest_metrics.json").is_file() else "",
    }


def write_tsv(rows: list[dict], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    header = list(rows[0].keys())
    with path.open("w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join(str(row.get(h, "")) for h in header) + "\n")


def write_md(exp_rows: list[dict], official_rows: list[dict], path: Path) -> None:
    lines = ["# AV-SELD Experiment Snapshot", ""]
    if exp_rows:
        lines.extend([
            "## Running / Recent Training",
            "",
            "| experiment | epoch | phase | total first->last | mask first->last | energy first->last | cls first->last | best mAP |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        for row in exp_rows:
            lines.append(
                f"| `{row['name']}` | {row['latest_epoch']} | {row['phase']} | "
                f"{row['tot_first']} -> {row['tot_last']} | "
                f"{row['mask_first']} -> {row['mask_last']} | "
                f"{row['energy_first']} -> {row['energy_last']} | "
                f"{row['cls_first']} -> {row['cls_last']} | {row['best_macro_mAP']} |"
            )
        lines.append("")
    if official_rows:
        lines.extend([
            "## Author529 Full Evaluation",
            "",
            "| model | macro mAP | AP50 | AP75 | Pearson |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in official_rows:
            lines.append(
                f"| `{row.get('model', '')}` | {fmt_float(row.get('macro_mAP'), 8)} | "
                f"{fmt_float(row.get('macro_AP50'), 8)} | {fmt_float(row.get('macro_AP75'), 8)} | "
                f"{fmt_float(row.get('macro_pearson_r'), 8)} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="experiments")
    parser.add_argument("--out-dir", default="experiments/summary_20260601")
    parser.add_argument("--experiment", action="append", default=[])
    parser.add_argument("--official-summary", action="append", default=[])
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_dirs = [Path(x) for x in args.experiment]
    if not exp_dirs:
        exp_dirs = [
            root / "formal_v10_alldev_roi_energy_mapeval_20260601_2040_v10_alldev_roi_streamcache_g0_b1",
            root / "formal_v10b_energy_only_alldev_mapeval_20260601_2212_v10b_energy_only_g2_b2",
        ]
    exp_rows = [summarize_experiment(p) for p in exp_dirs if p.exists()]

    official_rows = []
    official_paths = [Path(x) for x in args.official_summary]
    if not official_paths:
        official_paths = [
            root / "official_eval_author529_parallel_full_20260601" / "summary.tsv",
            root / "official_eval_author529_sweepbest_full_20260601" / "summary.tsv",
        ]
    for path in official_paths:
        official_rows.extend(read_official_summary(path))

    write_tsv(exp_rows, out_dir / "training_snapshot.tsv")
    write_tsv(official_rows, out_dir / "official_eval_snapshot.tsv")
    write_md(exp_rows, official_rows, out_dir / "summary.md")
    print(f"Wrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
