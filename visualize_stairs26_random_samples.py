#!/usr/bin/env python3

import argparse
import glob
import json
import math
import os
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw

from baseline_paths import FRAMES_BASE, LABELS_BASE
from visualize_stairs26_frame import (
    build_energy_maps,
    find_frame_path,
    infer_split_and_seq,
    load_frame_annotations,
    make_overlay,
    make_triptych,
    save_energy_map,
)


def candidate_seq_dirs(frames_root: Path, split_name: str, seq_name: str) -> list[Path]:
    return [
        frames_root / split_name / seq_name,
        frames_root / split_name / "3" / f"{seq_name}.mp4",
        frames_root / split_name / "4" / f"{seq_name}.mp4",
        frames_root / split_name / "6" / f"{seq_name}.mp4",
    ]


def existing_seq_dir(frames_root: Path, split_name: str, seq_name: str) -> Path | None:
    for path in candidate_seq_dirs(frames_root, split_name, seq_name):
        if path.is_dir():
            return path
    return None


def scan_available_frames(seq_dir: Path, seq_name: str) -> set[int]:
    patterns = [
        seq_dir / f"{seq_name}_*.png",
        seq_dir / f"{seq_name}_*.jpg",
        seq_dir / "*.png",
        seq_dir / "*.jpg",
    ]
    out = set()
    for pattern in patterns:
        for path_str in glob.glob(str(pattern)):
            name = os.path.basename(path_str)
            match = re.search(r"_(\d{4,5})\.(?:png|jpg)$", name, flags=re.IGNORECASE)
            if match:
                out.add(int(match.group(1)))
                continue
            stem = os.path.splitext(name)[0]
            if stem.isdigit():
                out.add(int(stem))
    return out


def eligible_samples(labels_root: Path, frames_root: Path) -> list[dict]:
    samples = []
    for split_dir in sorted(labels_root.iterdir()):
        if not split_dir.is_dir():
            continue
        for json_path in sorted(split_dir.glob("*.json")):
            split_name, seq_name = infer_split_and_seq(json_path)
            seq_dir = existing_seq_dir(frames_root, split_name, seq_name)
            if seq_dir is None:
                continue

            with json_path.open() as f:
                annotations = json.load(f).get("annotations", [])
            by_frame = {}
            for ann in annotations:
                frame_idx = int(ann["metadata_frame_index"])
                by_frame.setdefault(frame_idx, 0)
                by_frame[frame_idx] += 1

            disk_frames = scan_available_frames(seq_dir, seq_name)
            frame_candidates = sorted(fi for fi in by_frame if fi in disk_frames)
            if not frame_candidates:
                continue

            samples.append(
                {
                    "json_path": json_path,
                    "split_name": split_name,
                    "seq_name": seq_name,
                    "seq_dir": seq_dir,
                    "frame_candidates": frame_candidates,
                    "objects_per_frame": by_frame,
                }
            )
    return samples


def build_contact_sheet(title_lines: list[str], image_paths: list[Path], output_path: Path, cols: int = 2):
    thumbs = []
    labels = []
    thumb_w = 720
    thumb_h = 220
    label_h = 40

    for title, image_path in zip(title_lines, image_paths):
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (thumb_w, thumb_h + label_h), color=(18, 18, 18))
        x = (thumb_w - img.width) // 2
        y = (thumb_h - img.height) // 2
        canvas.paste(img, (x, y))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, thumb_h + 10), title, fill=(235, 235, 235))
        thumbs.append(canvas)
        labels.append(title)

    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), color=(10, 10, 10))
    for idx, thumb in enumerate(thumbs):
        x = (idx % cols) * thumb_w
        y = (idx // cols) * (thumb_h + label_h)
        sheet.paste(thumb, (x, y))

    sheet.save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Sample and visualize random STAIRS26 labeled frames.")
    parser.add_argument("--labels-root", default=LABELS_BASE)
    parser.add_argument("--frames-root", default=FRAMES_BASE)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260415)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    labels_root = Path(args.labels_root)
    frames_root = Path(args.frames_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    candidates = eligible_samples(labels_root, frames_root)
    if len(candidates) < args.count:
        raise ValueError(f"Only found {len(candidates)} eligible sequences, fewer than requested {args.count}.")

    selected_sequences = rng.sample(candidates, args.count)
    manifest = {
        "seed": args.seed,
        "labels_root": str(labels_root),
        "frames_root": str(frames_root),
        "count": args.count,
        "samples": [],
    }

    contact_titles = []
    contact_paths = []

    for idx, sample in enumerate(selected_sequences, start=1):
        frame_idx = rng.choice(sample["frame_candidates"])
        json_path = sample["json_path"]
        split_name = sample["split_name"]
        seq_name = sample["seq_name"]
        frame_annotations = load_frame_annotations(json_path, frame_idx)
        energy_map, objects = build_energy_maps(frame_annotations)
        frame_path = find_frame_path(frames_root, split_name, seq_name, frame_idx)
        frame_image = Image.open(frame_path).convert("RGB")

        sample_dir = out_dir / f"sample_{idx:02d}_{split_name}_{seq_name}_f{frame_idx:04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{seq_name}_frame{frame_idx:04d}"

        heatmap_path = sample_dir / f"{prefix}_energy_map.png"
        overlay_path = sample_dir / f"{prefix}_overlay.png"
        triptych_path = sample_dir / f"{prefix}_triptych.png"
        summary_path = sample_dir / f"{prefix}_summary.json"

        save_energy_map(
            heatmap_path,
            energy_map,
            objects,
            title=f"{seq_name} | frame {frame_idx} | {len(objects)} labeled sound objects",
        )
        overlay_image = make_overlay(frame_image, energy_map, objects)
        overlay_image.save(overlay_path)
        make_triptych(frame_image, heatmap_path, overlay_image).save(triptych_path)

        summary = {
            "sample_index": idx,
            "json_path": str(json_path),
            "frame_path": str(frame_path),
            "frame_idx": frame_idx,
            "split_name": split_name,
            "sequence_name": seq_name,
            "num_objects": len(objects),
            "objects": [
                {
                    "instance_id": obj["instance_id"],
                    "category_id": obj["category_id"],
                    "category_name": obj["category_name"],
                    "distance_cm": obj["distance_cm"],
                    "num_pixels": obj["num_pixels"],
                    "bbox_xyxy": list(obj["bbox"]),
                    "peak_amp": obj["peak_amp"],
                }
                for obj in objects
            ],
            "outputs": {
                "energy_map": str(heatmap_path),
                "overlay": str(overlay_path),
                "triptych": str(triptych_path),
            },
        }
        with summary_path.open("w") as f:
            json.dump(summary, f, indent=2)

        manifest["samples"].append(summary)
        contact_titles.append(
            f"{idx:02d} {split_name} {seq_name} f={frame_idx} objs={len(objects)}"
        )
        contact_paths.append(triptych_path)

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    contact_sheet_path = out_dir / "contact_sheet_triptychs.png"
    build_contact_sheet(contact_titles, contact_paths, contact_sheet_path, cols=2)

    print(json.dumps({"manifest": str(manifest_path), "contact_sheet": str(contact_sheet_path)}, indent=2))


if __name__ == "__main__":
    main()
