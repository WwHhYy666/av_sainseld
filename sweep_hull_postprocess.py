#!/usr/bin/env python3
"""Grid sweep for the hull/region post-processing path.

This is diagnostic only: it does not change checkpoints or training code.  The
network is run once with loose detection settings, then the cached tracks are
re-exported with many post-processing variants and evaluated with evaluate.py.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent


def _load_eval():
    spec = importlib.util.spec_from_file_location(
        "evaluate_for_hull_sweep", SCRIPT_DIR / "evaluate.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.evaluate_prediction_dir


evaluate_prediction_dir = _load_eval()


def _load_infer(infer_dir: Path):
    infer_dir = infer_dir.resolve()
    sys.path.insert(0, str(infer_dir))
    spec = importlib.util.spec_from_file_location(
        "run_inference_for_hull_sweep", infer_dir / "run_inference.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load run_inference.py from {infer_dir}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call_supported(fn, **kwargs):
    sig = inspect.signature(fn)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**accepted)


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


def _split_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _split_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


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
    return {
        "old": old,
        "new": {
            "score_thresh": getattr(roi_heads, "score_thresh", None),
            "nms_thresh": getattr(roi_heads, "nms_thresh", None),
            "detections_per_img": getattr(roi_heads, "detections_per_img", None),
        },
    }


def _select_sequences(infer, split: str, seqs: str):
    labels_base = getattr(infer, "LABELS_BASE")
    frames_base = getattr(infer, "FRAMES_BASE")
    infos = infer.get_sequence_infos(split, labels_base, frames_base)
    wanted = [item.strip() for item in seqs.split(",") if item.strip()]
    if not wanted:
        return infos, []
    by_name = {seq_name: item for item in infos for seq_name in [item[2]]}
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise RuntimeError(f"Missing sequences for split={split}: {missing}")
    return [by_name[name] for name in wanted], wanted


def _gate_presets():
    return [
        {
            "gate": "official",
            "min_hits": 2,
            "track_mean_score_thr": 0.20,
            "track_peak_score_thr": 0.35,
            "track_mean_score_thr_by_class": (
                "Music:0.15,Domestic sounds:0.18,"
                "Female speech:0.25,Male speech:0.25"
            ),
            "track_peak_score_thr_by_class": (
                "Music:0.25,Domestic sounds:0.30,"
                "Female speech:0.40,Male speech:0.40"
            ),
        },
        {
            "gate": "relaxed",
            "min_hits": 2,
            "track_mean_score_thr": 0.15,
            "track_peak_score_thr": 0.30,
            "track_mean_score_thr_by_class": (
                "Music:0.10,Domestic sounds:0.12,"
                "Female speech:0.18,Male speech:0.18"
            ),
            "track_peak_score_thr_by_class": (
                "Music:0.20,Domestic sounds:0.25,"
                "Female speech:0.30,Male speech:0.30"
            ),
        },
        {
            "gate": "loose",
            "min_hits": 1,
            "track_mean_score_thr": 0.10,
            "track_peak_score_thr": 0.25,
            "track_mean_score_thr_by_class": (
                "Music:0.08,Domestic sounds:0.10,"
                "Female speech:0.12,Male speech:0.12"
            ),
            "track_peak_score_thr_by_class": (
                "Music:0.15,Domestic sounds:0.20,"
                "Female speech:0.25,Male speech:0.25"
            ),
        },
        {
            "gate": "open",
            "min_hits": 1,
            "track_mean_score_thr": 0.0,
            "track_peak_score_thr": 0.0,
            "track_mean_score_thr_by_class": "",
            "track_peak_score_thr_by_class": "",
        },
    ]


def _cap_presets():
    return [
        {
            "cap": "tight6",
            "max_total_dets_per_frame": 6,
            "max_total_dets_per_frame_by_class": (
                "Female speech:1,Male speech:1,Domestic sounds:1,Music:2"
            ),
        },
        {
            "cap": "speech2_8",
            "max_total_dets_per_frame": 8,
            "max_total_dets_per_frame_by_class": (
                "Female speech:2,Male speech:2,Domestic sounds:1,Music:2"
            ),
        },
        {
            "cap": "loose10",
            "max_total_dets_per_frame": 10,
            "max_total_dets_per_frame_by_class": (
                "Female speech:2,Male speech:2,Domestic sounds:2,Music:3"
            ),
        },
        {
            "cap": "noclass8",
            "max_total_dets_per_frame": 8,
            "max_total_dets_per_frame_by_class": "",
        },
    ]


def _variant_name(v):
    mode = v["energy_export_mode"]
    if mode == "topk":
        return f"topk_k{v['energy_top_k']}_{v['gate']}_{v['cap']}"
    return (
        f"{mode}_k{v['energy_top_k']}_rel{v['energy_region_rel_thr']:.2f}"
        f"_pad{v['energy_region_pad']}_{v['gate']}_{v['cap']}"
    ).replace(".", "p")


def _build_variants(args):
    gates = _gate_presets()
    caps = _cap_presets()
    rels = _split_floats(args.region_rel_thrs)
    pads = _split_ints(args.region_pads)
    topks = _split_ints(args.energy_top_ks)

    variants = []
    for gate, cap, rel, pad, topk in itertools.product(gates, caps, rels, pads, topks):
        if args.preset == "compact" and gate["gate"] == "open" and cap["cap"] != "tight6":
            continue
        variant = {
            **gate,
            **cap,
            "energy_source": args.energy_source,
            "energy_export_mode": "hull",
            "energy_top_k": topk,
            "energy_export_thr": args.energy_export_thr,
            "energy_region_rel_thr": rel,
            "energy_region_pad": pad,
            "max_json_mb": args.max_json_mb,
        }
        variant["name"] = _variant_name(variant)
        variants.append(variant)

    if args.include_region:
        for gate, cap, rel, topk in itertools.product(gates[:3], caps[:3], rels, topks):
            variant = {
                **gate,
                **cap,
                "energy_source": args.energy_source,
                "energy_export_mode": "region",
                "energy_top_k": topk,
                "energy_export_thr": args.energy_export_thr,
                "energy_region_rel_thr": rel,
                "energy_region_pad": 1,
                "max_json_mb": args.max_json_mb,
            }
            variant["name"] = _variant_name(variant)
            variants.append(variant)

    if args.include_topk_controls:
        for gate, cap, topk in itertools.product(gates[:3], caps[:2], [20, 60, 100]):
            variant = {
                **gate,
                **cap,
                "energy_source": args.energy_source,
                "energy_export_mode": "topk",
                "energy_top_k": topk,
                "energy_export_thr": args.energy_export_thr,
                "energy_region_rel_thr": 0.25,
                "energy_region_pad": 0,
                "max_json_mb": args.max_json_mb,
            }
            variant["name"] = _variant_name(variant)
            variants.append(variant)

    seen = set()
    unique = []
    for variant in variants:
        if variant["name"] in seen:
            continue
        seen.add(variant["name"])
        unique.append(variant)
    variant_name_regex = getattr(args, "variant_name_regex", "")
    if variant_name_regex:
        pattern = re.compile(variant_name_regex)
        unique = [variant for variant in unique if pattern.search(variant["name"])]
    return unique


def _write_tsv(path: Path, rows: list[dict]):
    columns = [
        "rank",
        "name",
        "macro_mAP",
        "macro_AP50",
        "macro_AP75",
        "micro_mAP",
        "micro_AP50",
        "micro_AP75",
        "macro_pearson_r",
        "micro_pearson_r",
        "n_det",
        "json_mb",
        "gate",
        "cap",
        "mode",
        "top_k",
        "rel_thr",
        "pad",
        "pred_dir",
    ]
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for rank, row in enumerate(rows, 1):
            values = []
            for col in columns:
                value = rank if col == "rank" else row.get(col)
                if isinstance(value, float):
                    values.append(f"{value:.8g}")
                else:
                    values.append("" if value is None else str(value))
            fh.write("\t".join(values) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer_dir", required=True)
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--seqs", default="")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--gpu_acoustic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preset", choices=("compact", "wide"), default="compact")
    parser.add_argument("--energy_source", default="roi")
    parser.add_argument("--energy_top_ks", default="100")
    parser.add_argument("--energy_export_thr", type=float, default=0.10)
    parser.add_argument("--region_rel_thrs", default="0.15,0.20,0.25,0.30")
    parser.add_argument("--region_pads", default="0,1,2")
    parser.add_argument("--include_region", action="store_true")
    parser.add_argument("--include_topk_controls", action="store_true")
    parser.add_argument(
        "--variant_name_regex",
        default="",
        help="Optional regex filter applied to generated variant names.",
    )
    parser.add_argument("--max_json_mb", type=float, default=19.5)
    parser.add_argument("--internal_score_thr", type=float, default=0.0)
    parser.add_argument("--internal_nms", type=float, default=0.50)
    parser.add_argument("--internal_detections_per_img", type=int, default=300)
    parser.add_argument("--raw_score_thr", type=float, default=0.005)
    parser.add_argument("--raw_nms_iou_thr", type=float, default=0.50)
    parser.add_argument("--raw_max_dets_per_class", type=int, default=16)
    parser.add_argument("--raw_iou_thr", type=float, default=0.30)
    parser.add_argument("--raw_max_age", type=int, default=5)
    parser.add_argument("--coast_decay", type=float, default=0.90)
    parser.add_argument("--n_comp_seqs", type=int, default=0)
    parser.add_argument("--n_comp_frames", type=int, default=0)
    parser.add_argument(
        "--quiet_eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write verbose evaluate.py output to each variant's evaluate.log.",
    )
    args = parser.parse_args()

    infer = _load_infer(Path(args.infer_dir))
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    sequence_infos, wanted = _select_sequences(infer, args.split, args.seqs)
    labels_base = getattr(infer, "LABELS_BASE")
    frames_base = getattr(infer, "FRAMES_BASE")

    print(f"[SWEEP] infer_dir  : {Path(args.infer_dir).resolve()}")
    print(f"[SWEEP] exp_dir    : {Path(args.exp_dir).resolve()}")
    print(f"[SWEEP] checkpoint : {Path(args.checkpoint).resolve()}")
    print(f"[SWEEP] out_root   : {out_root}")
    print(f"[SWEEP] split/seqs : {args.split} / {', '.join(wanted) if wanted else 'all'}")
    print(f"[SWEEP] device     : {getattr(infer, 'DEVICE', 'unknown')}")

    model = _call_supported(
        infer.load_model,
        checkpoint_path=str(Path(args.checkpoint).resolve()),
        num_classes=getattr(infer, "NUM_CLASSES", 14),
    )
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
            uplam_checkpoint=getattr(infer, "UPLAM_CHECKPOINT"),
            device=getattr(infer, "DEVICE"),
            num_bands=getattr(infer, "N_ACOUSTIC", 9),
        )

    speech_prior_extractor = None
    if getattr(model, "use_speech_prior", False) and hasattr(infer, "SpeechPriorExtractor"):
        speech_prior_extractor = infer.SpeechPriorExtractor(
            bundle_name=getattr(model, "speech_prior_bundle", "WAVLM_BASE_PLUS"),
            device=getattr(infer, "DEVICE"),
            context_sec=getattr(model, "speech_prior_context_sec", 1.0),
            cache_size=int(os.environ.get("DCASE2026_SPEECH_PRIOR_CACHE_SIZE", "512")),
            use_amp=True,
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
        raw_results[seq_name] = _call_supported(
            infer.run_inference_on_sequence,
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
            speech_prior_extractor=speech_prior_extractor,
        )
        raw_meta.append(
            {
                "seq_name": seq_name,
                "frames": len(all_ids),
                "annotated_frames": len(annotated_ids),
                "disk_frames": len(disk_ids),
            }
        )

    variants = _build_variants(args)
    print(f"\n[SWEEP] variants: {len(variants)}")
    rows = []
    for vidx, variant in enumerate(variants, 1):
        name = variant["name"]
        variant_dir = out_root / name
        pred_dir = variant_dir / "preds"
        eval_dir = variant_dir / "eval"
        pred_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[SWEEP] Export/eval {vidx}/{len(variants)}: {name}")

        seq_summaries = []
        total_annotations = 0
        total_json_bytes = 0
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
            json_info = _call_supported(
                infer.dump_inference_json,
                export_view=export_view,
                save_path=str(out_json),
                energy_top_k=variant["energy_top_k"],
                energy_export_thr=variant["energy_export_thr"],
                energy_source=variant["energy_source"],
                energy_export_mode=variant["energy_export_mode"],
                energy_region_rel_thr=variant["energy_region_rel_thr"],
                energy_region_pad=variant["energy_region_pad"],
                max_json_mb=variant["max_json_mb"],
            )
            total_annotations += int(json_info["num_annotations"])
            total_json_bytes += int(out_json.stat().st_size)
            seq_summaries.append(
                {
                    "seq_name": seq_name,
                    **export_view["summary"],
                    **json_info,
                    "json_size_kb": out_json.stat().st_size / 1024.0,
                }
            )

        eval_log = variant_dir / "evaluate.log"
        if args.quiet_eval:
            with eval_log.open("w", encoding="utf-8") as log_fh:
                with contextlib.redirect_stdout(log_fh):
                    metrics = evaluate_prediction_dir(
                        pred_dir=str(pred_dir),
                        gt_dir=labels_base,
                        frames_base=frames_base,
                        output_dir=str(eval_dir),
                        n_comp_seqs=args.n_comp_seqs,
                        n_comp_frames=args.n_comp_frames,
                    )
        else:
            metrics = evaluate_prediction_dir(
                pred_dir=str(pred_dir),
                gt_dir=labels_base,
                frames_base=frames_base,
                output_dir=str(eval_dir),
                n_comp_seqs=args.n_comp_seqs,
                n_comp_frames=args.n_comp_frames,
            )
        row = {
            "name": name,
            "macro_mAP": _safe_float(metrics.get("macro_mAP")),
            "macro_AP50": _safe_float(metrics.get("macro_AP50")),
            "macro_AP75": _safe_float(metrics.get("macro_AP75")),
            "micro_mAP": _safe_float(metrics.get("micro_mAP")),
            "micro_AP50": _safe_float(metrics.get("micro_AP50")),
            "micro_AP75": _safe_float(metrics.get("micro_AP75")),
            "macro_pearson_r": _safe_float(metrics.get("macro_pearson_r")),
            "micro_pearson_r": _safe_float(metrics.get("micro_pearson_r")),
            "n_det": total_annotations,
            "json_mb": total_json_bytes / 1024.0 / 1024.0,
            "gate": variant["gate"],
            "cap": variant["cap"],
            "mode": variant["energy_export_mode"],
            "top_k": variant["energy_top_k"],
            "rel_thr": variant["energy_region_rel_thr"],
            "pad": variant["energy_region_pad"],
            "pred_dir": str(pred_dir),
        }
        rows.append(row)
        rows_sorted = sorted(
            rows,
            key=lambda r: (
                r.get("macro_mAP") if r.get("macro_mAP") is not None else -1,
                r.get("macro_AP50") if r.get("macro_AP50") is not None else -1,
            ),
            reverse=True,
        )
        _write_tsv(out_root / "summary.tsv", rows_sorted)

        payload = {
            "variant": variant,
            "row": row,
            "metrics": metrics,
            "sequence_summaries": seq_summaries,
        }
        with (variant_dir / "summary.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    rows_sorted = sorted(
        rows,
        key=lambda r: (
            r.get("macro_mAP") if r.get("macro_mAP") is not None else -1,
            r.get("macro_AP50") if r.get("macro_AP50") is not None else -1,
        ),
        reverse=True,
    )
    meta = {
        "infer_dir": str(Path(args.infer_dir).resolve()),
        "exp_dir": str(Path(args.exp_dir).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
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
        "rows": rows_sorted,
    }
    with (out_root / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    _write_tsv(out_root / "summary.tsv", rows_sorted)

    print(f"\n[SWEEP] done: {out_root}")
    print((out_root / "summary.tsv").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
