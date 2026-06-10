#!/usr/bin/env python3
"""Small post-processing sweep for the v5b checkpoint.

The script runs the network once with loose detection settings, then exports
multiple JSON variants from the cached per-frame tracks.  It is intentionally
diagnostic: no training code or checkpoint weights are modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import run_inference as infer
from baseline_paths import FRAMES_BASE, LABELS_BASE
from evaluate import evaluate_prediction_dir


DEFAULT_EXP_DIR = (
    "experiments/"
    "formal_v5b_gtauxoff_acs120k_ddp2_fastcache_20260518_"
    "v5b_gtauxoff_g01_w4_b12_120k"
)
DEFAULT_SEQS = (
    "fold4_room8_mix001,"
    "fold4_room10_mix008,"
    "fold4_room24_mix005,"
    "fold4_room2_mix001"
)


def _set_detector_loose(model, *, internal_score_thr, detections_per_img, internal_nms):
    roi_heads = getattr(getattr(model, "det", None), "roi_heads", None)
    if roi_heads is None:
        return {}

    old = {
        "score_thresh": getattr(roi_heads, "score_thresh", None),
        "nms_thresh": getattr(roi_heads, "nms_thresh", None),
        "detections_per_img": getattr(roi_heads, "detections_per_img", None),
    }
    if hasattr(roi_heads, "score_thresh"):
        roi_heads.score_thresh = float(internal_score_thr)
    if hasattr(roi_heads, "nms_thresh"):
        roi_heads.nms_thresh = float(internal_nms)
    if hasattr(roi_heads, "detections_per_img"):
        roi_heads.detections_per_img = int(detections_per_img)
    new = {
        "score_thresh": getattr(roi_heads, "score_thresh", None),
        "nms_thresh": getattr(roi_heads, "nms_thresh", None),
        "detections_per_img": getattr(roi_heads, "detections_per_img", None),
    }
    return {"old": old, "new": new}


def _select_sequences(split: str, wanted: list[str]):
    infos = infer.get_sequence_infos(split, LABELS_BASE, FRAMES_BASE)
    by_name = {seq_name: item for item in infos for seq_name in [item[2]]}
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise RuntimeError(f"Missing sequences for split={split}: {missing}")
    return [by_name[name] for name in wanted]


def _safe_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return value
    if np.isnan(value):
        return None
    return value


def _variant_table():
    common_official_gates = {
        "track_mean_score_thr": 0.20,
        "track_peak_score_thr": 0.35,
        "track_mean_score_thr_by_class": (
            "Music:0.15,Domestic sounds:0.15,"
            "Female speech:0.20,Male speech:0.20"
        ),
        "track_peak_score_thr_by_class": (
            "Music:0.25,Domestic sounds:0.30,"
            "Female speech:0.35,Male speech:0.35"
        ),
        "max_total_dets_per_frame_by_class": (
            "Female speech:1,Male speech:1,Domestic sounds:1,Music:2"
        ),
    }
    return [
        {
            "name": "official_epoch006_like_top60_thr012",
            "min_hits": 2,
            "max_total_dets_per_frame": 5,
            "energy_top_k": 60,
            "energy_export_thr": 0.12,
            **common_official_gates,
        },
        {
            "name": "official_gates_top60_thr000",
            "min_hits": 2,
            "max_total_dets_per_frame": 5,
            "energy_top_k": 60,
            "energy_export_thr": 0.0,
            **common_official_gates,
        },
        {
            "name": "official_gates_top20_thr000",
            "min_hits": 2,
            "max_total_dets_per_frame": 5,
            "energy_top_k": 20,
            "energy_export_thr": 0.0,
            **common_official_gates,
        },
        {
            "name": "loose_hits1_cap5_top60_thr000",
            "min_hits": 1,
            "track_mean_score_thr": 0.0,
            "track_peak_score_thr": 0.0,
            "track_mean_score_thr_by_class": "",
            "track_peak_score_thr_by_class": "",
            "max_total_dets_per_frame": 5,
            "max_total_dets_per_frame_by_class": "",
            "energy_top_k": 60,
            "energy_export_thr": 0.0,
        },
        {
            "name": "loose_hits1_cap5_top20_thr000",
            "min_hits": 1,
            "track_mean_score_thr": 0.0,
            "track_peak_score_thr": 0.0,
            "track_mean_score_thr_by_class": "",
            "track_peak_score_thr_by_class": "",
            "max_total_dets_per_frame": 5,
            "max_total_dets_per_frame_by_class": "",
            "energy_top_k": 20,
            "energy_export_thr": 0.0,
        },
        {
            "name": "loose_hits2_cap5_top60_thr000",
            "min_hits": 2,
            "track_mean_score_thr": 0.0,
            "track_peak_score_thr": 0.0,
            "track_mean_score_thr_by_class": "",
            "track_peak_score_thr_by_class": "",
            "max_total_dets_per_frame": 5,
            "max_total_dets_per_frame_by_class": "",
            "energy_top_k": 60,
            "energy_export_thr": 0.0,
        },
        {
            "name": "loose_hits1_cap8_top20_thr000",
            "min_hits": 1,
            "track_mean_score_thr": 0.0,
            "track_peak_score_thr": 0.0,
            "track_mean_score_thr_by_class": "",
            "track_peak_score_thr_by_class": "",
            "max_total_dets_per_frame": 8,
            "max_total_dets_per_frame_by_class": "",
            "energy_top_k": 20,
            "energy_export_thr": 0.0,
        },
    ]


def _write_tsv(path: Path, rows: list[dict]):
    columns = [
        "name",
        "macro_mAP",
        "macro_AP50",
        "micro_mAP",
        "micro_AP50",
        "macro_pearson_r",
        "num_annotations",
        "num_pred_files",
        "pred_dir",
    ]
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in rows:
            values = []
            for col in columns:
                value = row.get(col)
                if isinstance(value, float):
                    values.append(f"{value:.8g}")
                else:
                    values.append("" if value is None else str(value))
            fh.write("\t".join(values) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", default=DEFAULT_EXP_DIR)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seqs", default=DEFAULT_SEQS)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--gpu_acoustic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--internal_score_thr", type=float, default=0.0)
    parser.add_argument("--internal_nms", type=float, default=0.50)
    parser.add_argument("--internal_detections_per_img", type=int, default=300)
    parser.add_argument("--raw_score_thr", type=float, default=0.005)
    parser.add_argument("--raw_nms_iou_thr", type=float, default=0.50)
    parser.add_argument("--raw_max_dets_per_class", type=int, default=12)
    parser.add_argument("--raw_iou_thr", type=float, default=0.30)
    parser.add_argument("--raw_max_age", type=int, default=5)
    parser.add_argument("--coast_decay", type=float, default=0.90)
    parser.add_argument("--n_comp_seqs", type=int, default=0)
    parser.add_argument("--n_comp_frames", type=int, default=0)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir).resolve()
    checkpoint = Path(args.checkpoint or exp_dir / "energy_seg_best.pth").resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_dir or exp_dir / f"postprocess_sweep_{stamp}").resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    wanted = [item.strip() for item in args.seqs.split(",") if item.strip()]
    sequence_infos = _select_sequences(args.split, wanted)

    print(f"[SWEEP] exp_dir    : {exp_dir}")
    print(f"[SWEEP] checkpoint : {checkpoint}")
    print(f"[SWEEP] out_root   : {out_root}")
    print(f"[SWEEP] sequences  : {', '.join(wanted)}")
    print(f"[SWEEP] device     : {infer.DEVICE}")

    model = infer.load_model(str(checkpoint), infer.NUM_CLASSES)
    detector_patch = _set_detector_loose(
        model,
        internal_score_thr=args.internal_score_thr,
        detections_per_img=args.internal_detections_per_img,
        internal_nms=args.internal_nms,
    )
    print(f"[SWEEP] detector thresholds: {detector_patch}")

    acoustic_extractor = None
    if args.gpu_acoustic:
        acoustic_extractor = infer.AcousticFeatureExtractor(
            uplam_checkpoint=infer.UPLAM_CHECKPOINT,
            device=infer.DEVICE,
            num_bands=infer.N_ACOUSTIC,
        )

    raw_results = {}
    raw_meta = []
    raw_t0 = time.time()
    for idx, (json_path, seq_dir, seq_name) in enumerate(sequence_infos, 1):
        print(f"\n[SWEEP] Raw pass {idx}/{len(sequence_infos)}: {seq_name}")
        all_ids, annotated_ids, disk_ids = infer.resolve_sequence_frame_indices(
            json_path, seq_dir, seq_name
        )
        print(
            f"[SWEEP] frames={len(all_ids)} "
            f"annotated={len(annotated_ids)} disk={len(disk_ids)}"
        )
        results = infer.run_inference_on_sequence(
            model=model,
            seq_dir=seq_dir,
            seq_name=seq_name,
            frame_indices=all_ids,
            score_thr=args.raw_score_thr,
            nms_iou_thr=args.raw_nms_iou_thr,
            max_dets_per_class=args.raw_max_dets_per_class,
            min_hits=1,
            iou_thr=args.raw_iou_thr,
            max_age=args.raw_max_age,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            coast_decay=args.coast_decay,
            gpu_acoustic=args.gpu_acoustic,
            acoustic_extractor=acoustic_extractor,
            speech_prior_extractor=None,
        )
        raw_results[seq_name] = results
        raw_meta.append(
            {
                "seq_name": seq_name,
                "frames": len(all_ids),
                "annotated_frames": len(annotated_ids),
                "disk_frames": len(disk_ids),
            }
        )

    variants = _variant_table()
    rows = []
    for variant in variants:
        name = variant["name"]
        variant_dir = out_root / name
        pred_dir = variant_dir / "inference_outputs"
        eval_dir = variant_dir / "eval"
        pred_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[SWEEP] Export/eval: {name}")

        seq_summaries = []
        total_annotations = 0
        for _, _, seq_name in sequence_infos:
            export_view = infer.build_export_view(
                raw_results[seq_name],
                min_hits=variant["min_hits"],
                track_mean_score_thr=variant["track_mean_score_thr"],
                track_peak_score_thr=variant["track_peak_score_thr"],
                track_mean_score_thr_by_class=variant["track_mean_score_thr_by_class"],
                track_peak_score_thr_by_class=variant["track_peak_score_thr_by_class"],
                max_total_dets_per_frame=variant["max_total_dets_per_frame"],
                max_total_dets_per_frame_by_class=variant[
                    "max_total_dets_per_frame_by_class"
                ],
            )
            out_json = pred_dir / f"{seq_name}_inference.json"
            json_info = infer.dump_inference_json(
                export_view=export_view,
                save_path=str(out_json),
                energy_top_k=variant["energy_top_k"],
                energy_export_thr=variant["energy_export_thr"],
            )
            total_annotations += int(json_info["num_annotations"])
            seq_summaries.append(
                {
                    "seq_name": seq_name,
                    **export_view["summary"],
                    **json_info,
                    "json_size_kb": out_json.stat().st_size / 1024.0,
                }
            )

        metrics = evaluate_prediction_dir(
            pred_dir=str(pred_dir),
            gt_dir=LABELS_BASE,
            frames_base=FRAMES_BASE,
            output_dir=str(eval_dir),
            n_comp_seqs=args.n_comp_seqs,
            n_comp_frames=args.n_comp_frames,
        )
        row = {
            "name": name,
            "macro_mAP": _safe_float(metrics.get("macro_mAP")),
            "macro_AP50": _safe_float(metrics.get("macro_AP50")),
            "micro_mAP": _safe_float(metrics.get("micro_mAP")),
            "micro_AP50": _safe_float(metrics.get("micro_AP50")),
            "macro_pearson_r": _safe_float(metrics.get("macro_pearson_r")),
            "num_annotations": total_annotations,
            "num_pred_files": len(sequence_infos),
            "pred_dir": str(pred_dir),
        }
        rows.append(row)

        payload = {
            "variant": variant,
            "row": row,
            "metrics": metrics,
            "sequence_summaries": seq_summaries,
        }
        with (variant_dir / "summary.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        _write_tsv(out_root / "summary.tsv", rows)

    meta = {
        "exp_dir": str(exp_dir),
        "checkpoint": str(checkpoint),
        "out_root": str(out_root),
        "split": args.split,
        "sequences": wanted,
        "raw_elapsed_sec": time.time() - raw_t0,
        "raw_settings": {
            "internal_score_thr": args.internal_score_thr,
            "internal_nms": args.internal_nms,
            "internal_detections_per_img": args.internal_detections_per_img,
            "raw_score_thr": args.raw_score_thr,
            "raw_nms_iou_thr": args.raw_nms_iou_thr,
            "raw_max_dets_per_class": args.raw_max_dets_per_class,
            "raw_iou_thr": args.raw_iou_thr,
            "raw_max_age": args.raw_max_age,
            "coast_decay": args.coast_decay,
        },
        "detector_patch": detector_patch,
        "raw_sequence_meta": raw_meta,
        "rows": rows,
    }
    with (out_root / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    _write_tsv(out_root / "summary.tsv", rows)

    print(f"\n[SWEEP] done: {out_root}")
    print((out_root / "summary.tsv").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
