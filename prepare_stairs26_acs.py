#!/usr/bin/env python3
"""
Prepare offline ACS-style augmented STAIRS26 data.

The original AV-SELD ACS augmentation applies one of eight spherical
coordinate transforms to audio channels, labels, and video frames. STAIRS26
uses 32-channel Eigenmike audio and dense 360x180 acoustic-image labels, so
this script adapts ACS as follows:

- labels: transform every [x, y, amplitude] segmentation point on a 360x180
  equirectangular canvas;
- audio: permute 32 Eigenmike channels by transforming microphone positions on
  the sphere and assigning each source channel to the nearest target capsule;
- frames: symlink the already-extracted STARSS23 ACS frame directories.

The output layout is directly usable by the current baseline through:

  DCASE2026_STAIRS26_ROOT=<out_root>
  DCASE2026_FRAMES_BASE=<out_root>/frames_dev
  DCASE2026_LABELS_BASE=<out_root>/labels_dev
  DCASE2026_MIC_BASE=<out_root>/eigen_dev
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment


ACS_CASES = (1, 2, 3, 4, 5, 6, 7, 8)
TRAIN_SPLITS = ("dev-train-sony", "dev-train-tau")
TEST_SPLITS = ("dev-test-sony", "dev-test-tau")
EIGENMIKE_POSITIONS = {
    "1": [69, 0, 0.042], "2": [90, 32, 0.042], "3": [111, 0, 0.042], "4": [90, 328, 0.042],
    "5": [32, 0, 0.042], "6": [55, 45, 0.042], "7": [90, 69, 0.042], "8": [125, 45, 0.042],
    "9": [148, 0, 0.042], "10": [125, 315, 0.042], "11": [90, 291, 0.042], "12": [55, 315, 0.042],
    "13": [21, 91, 0.042], "14": [58, 90, 0.042], "15": [121, 90, 0.042], "16": [159, 89, 0.042],
    "17": [69, 180, 0.042], "18": [90, 212, 0.042], "19": [111, 180, 0.042], "20": [90, 148, 0.042],
    "21": [32, 180, 0.042], "22": [55, 225, 0.042], "23": [90, 249, 0.042], "24": [125, 225, 0.042],
    "25": [148, 180, 0.042], "26": [125, 135, 0.042], "27": [90, 111, 0.042], "28": [55, 135, 0.042],
    "29": [21, 269, 0.042], "30": [58, 270, 0.042], "31": [122, 270, 0.042], "32": [159, 271, 0.042],
}


def wrap_azimuth(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def transform_az_el(az: float, el: float, case: int) -> tuple[float, float]:
    if case == 1:
        return wrap_azimuth(az - 90.0), -el
    if case == 2:
        return wrap_azimuth(-az - 90.0), el
    if case == 3:
        return wrap_azimuth(az), el
    if case == 4:
        return wrap_azimuth(-az), -el
    if case == 5:
        return wrap_azimuth(az + 90.0), -el
    if case == 6:
        return wrap_azimuth(-az + 90.0), el
    if case == 7:
        return wrap_azimuth(az + 180.0), el
    if case == 8:
        return wrap_azimuth(-az + 180.0), -el
    raise ValueError(f"Unsupported ACS case: {case}")


def transform_xy(x: float, y: float, case: int, width: int = 360, height: int = 180) -> tuple[float, float]:
    # STAIRS26 labels use a 360x180 equirectangular image. x=180 corresponds
    # roughly to azimuth 0 degrees; y=90 corresponds roughly to elevation 0.
    az = (float(x) / float(width)) * 360.0 - 180.0
    el = 90.0 - (float(y) / float(height)) * 180.0
    az_new, el_new = transform_az_el(az, el, case)
    x_new = ((az_new + 180.0) / 360.0) * float(width)
    y_new = ((90.0 - el_new) / 180.0) * float(height)
    x_new = x_new % float(width)
    y_new = min(max(y_new, 0.0), float(height - 1))
    return x_new, y_new


def transform_segmentation(segmentation, case: int, width: int, height: int):
    transformed = []
    for part in segmentation:
        if not part:
            transformed.append(part)
            continue
        out_part = []
        for triplet in part:
            if len(triplet) < 3:
                out_part.append(triplet)
                continue
            x_new, y_new = transform_xy(triplet[0], triplet[1], case, width=width, height=height)
            out_part.append([x_new, y_new, triplet[2]])
        transformed.append(out_part)
    return transformed


def transform_label_file(src: Path, dst: Path, case: int, width: int, height: int, overwrite: bool) -> str:
    if dst.exists() and not overwrite:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if case == 3:
        safe_symlink(src, dst, overwrite=overwrite)
        return "link"

    with src.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    for ann in payload.get("annotations", []):
        if "segmentation" in ann:
            ann["segmentation"] = transform_segmentation(
                ann["segmentation"],
                case,
                width=width,
                height=height,
            )

    with dst.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    return "write"


def sph_to_cart(colat_deg: float, az_deg: float) -> np.ndarray:
    colat = math.radians(float(colat_deg))
    az = math.radians(float(az_deg))
    return np.array(
        [
            math.sin(colat) * math.cos(az),
            math.sin(colat) * math.sin(az),
            math.cos(colat),
        ],
        dtype=np.float64,
    )


def audio_channel_mapping(case: int) -> list[int]:
    nominal = []
    transformed = []
    for idx in range(1, 33):
        colat, az, _radius = EIGENMIKE_POSITIONS[str(idx)]
        el = 90.0 - float(colat)
        nominal.append(sph_to_cart(colat, az))
        az_new, el_new = transform_az_el(float(az), el, case)
        transformed.append(sph_to_cart(90.0 - el_new, az_new))

    nominal = np.stack(nominal, axis=0)
    transformed = np.stack(transformed, axis=0)
    # Cost[source, target] = angular distance proxy after transforming source.
    cost = 1.0 - transformed @ nominal.T
    source_idx, target_idx = linear_sum_assignment(cost)
    mapping = [-1] * len(nominal)
    for src, tgt in zip(source_idx.tolist(), target_idx.tolist()):
        mapping[tgt] = src
    if any(src < 0 for src in mapping):
        raise RuntimeError(f"Incomplete ACS channel mapping for case {case}: {mapping}")
    return mapping


def safe_symlink(src: Path, dst: Path, overwrite: bool = False):
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    rel_src = os.path.relpath(src, dst.parent)
    os.symlink(rel_src, dst)


def transform_wav_file(src: Path, dst: Path, case: int, overwrite: bool, blocksize: int) -> str:
    if dst.exists() and not overwrite:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if case == 3:
        safe_symlink(src, dst, overwrite=overwrite)
        return "link"

    mapping = audio_channel_mapping(case)
    info = sf.info(str(src))
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    with sf.SoundFile(str(src), mode="r") as in_fh, sf.SoundFile(
        str(tmp),
        mode="w",
        samplerate=info.samplerate,
        channels=info.channels,
        subtype=info.subtype,
        format=info.format,
    ) as out_fh:
        if info.channels != 32:
            raise ValueError(f"Expected 32-channel Eigenmike WAV, got {info.channels}: {src}")
        while True:
            block = in_fh.read(blocksize, dtype="float32", always_2d=True)
            if block.size == 0:
                break
            out_fh.write(block[:, mapping])

    tmp.replace(dst)
    return "write"


def seq_name_from_label(label_path: Path) -> str:
    name = label_path.stem
    return name[:-4] if name.endswith("_std") else name


def link_frames(starss_frames: Path, out_frames: Path, base_split: str, out_split: str, seq_name: str, case: int, overwrite: bool) -> str:
    src = starss_frames / base_split / str(case) / f"{seq_name}.mp4"
    dst = out_frames / out_split / seq_name
    if not src.is_dir():
        return "missing"
    safe_symlink(src, dst, overwrite=overwrite)
    return "link"


def write_readme(out_root: Path, cases: tuple[int, ...], width: int, height: int):
    readme = out_root / "README_ACS.md"
    readme.write_text(
        "\n".join(
            [
                "# STAIRS26 ACS Augmented Backup",
                "",
                "This folder was generated by `prepare_stairs26_acs.py`.",
                "",
                "Layout:",
                "- `labels_dev/dev-train-*_acsN`: ACS-transformed training labels.",
                "- `eigen_dev/dev-train-*_acsN`: ACS-transformed Eigenmike WAVs.",
                "- `frames_dev/dev-train-*_acsN`: symlinks to STARSS23 ACS frame directories.",
                "- `dev-test-*` splits are original case-3 validation data symlinked for convenience.",
                "",
                "To train from this backup later:",
                "```bash",
                f"export DCASE2026_STAIRS26_ROOT={out_root}",
                f"export DCASE2026_FRAMES_BASE={out_root / 'frames_dev'}",
                f"export DCASE2026_LABELS_BASE={out_root / 'labels_dev'}",
                f"export DCASE2026_MIC_BASE={out_root / 'eigen_dev'}",
                "```",
                "",
                f"ACS cases: {', '.join(str(c) for c in cases)}",
                f"Label canvas: {width}x{height}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def parse_cases(raw: str) -> tuple[int, ...]:
    cases = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    invalid = [c for c in cases if c not in ACS_CASES]
    if invalid:
        raise ValueError(f"Invalid ACS cases: {invalid}")
    return cases


def main():
    parser = argparse.ArgumentParser(description="Prepare STAIRS26 ACS augmented backup data.")
    parser.add_argument("--stairs-root", default="/home/yishuoyang/dataset/decase_challenge/STAIRS26")
    parser.add_argument("--starss-frames", default="/home/yishuoyang/dataset/decase_challenge/data_dcase2023_task3/frames_dev")
    parser.add_argument("--out-root", default="/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426")
    parser.add_argument("--cases", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--blocksize", type=int, default=24000 * 20)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    stairs_root = Path(args.stairs_root).resolve()
    starss_frames = Path(args.starss_frames).resolve()
    out_root = Path(args.out_root).resolve()
    cases = parse_cases(args.cases)

    labels_src = stairs_root / "labels_dev"
    eigen_src = stairs_root / "eigen_dev"
    labels_out = out_root / "labels_dev"
    eigen_out = out_root / "eigen_dev"
    frames_out = out_root / "frames_dev"
    out_root.mkdir(parents=True, exist_ok=True)
    write_readme(out_root, cases, args.width, args.height)

    manifest = {
        "source_stairs_root": str(stairs_root),
        "source_starss_frames": str(starss_frames),
        "out_root": str(out_root),
        "cases": list(cases),
        "train_splits": list(TRAIN_SPLITS),
        "test_splits": list(TEST_SPLITS),
        "counts": {
            "labels_written": 0,
            "labels_linked": 0,
            "labels_skipped": 0,
            "audio_written": 0,
            "audio_linked": 0,
            "audio_skipped": 0,
            "frame_links": 0,
            "frame_missing": 0,
        },
        "audio_mappings": {str(c): audio_channel_mapping(c) for c in cases},
    }

    for split in TRAIN_SPLITS:
        label_files = sorted((labels_src / split).glob("*_std.json"))
        for case in cases:
            out_split = f"{split}_acs{case}"
            print(f"[ACS] split={split} case={case} files={len(label_files)}", flush=True)
            for label_path in label_files:
                seq_name = seq_name_from_label(label_path)
                label_dst = labels_out / out_split / label_path.name
                action = transform_label_file(
                    label_path,
                    label_dst,
                    case,
                    width=args.width,
                    height=args.height,
                    overwrite=args.overwrite,
                )
                label_count_key = {
                    "write": "labels_written",
                    "link": "labels_linked",
                    "skip": "labels_skipped",
                }[action]
                manifest["counts"][label_count_key] += 1

                wav_src = eigen_src / split / f"{seq_name}.wav"
                wav_dst = eigen_out / out_split / f"{seq_name}.wav"
                audio_action = transform_wav_file(
                    wav_src,
                    wav_dst,
                    case,
                    overwrite=args.overwrite,
                    blocksize=args.blocksize,
                )
                audio_count_key = {
                    "write": "audio_written",
                    "link": "audio_linked",
                    "skip": "audio_skipped",
                }[audio_action]
                manifest["counts"][audio_count_key] += 1

                frame_action = link_frames(
                    starss_frames,
                    frames_out,
                    split,
                    out_split,
                    seq_name,
                    case,
                    overwrite=args.overwrite,
                )
                if frame_action == "missing":
                    manifest["counts"]["frame_missing"] += 1
                else:
                    manifest["counts"]["frame_links"] += 1

            with (out_root / "manifest.json").open("w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2)

    for split in TEST_SPLITS:
        label_files = sorted((labels_src / split).glob("*_std.json"))
        print(f"[ACS] validation split={split} original case3 files={len(label_files)}", flush=True)
        for label_path in label_files:
            seq_name = seq_name_from_label(label_path)
            safe_symlink(label_path, labels_out / split / label_path.name, overwrite=args.overwrite)
            manifest["counts"]["labels_linked"] += 1
            safe_symlink(eigen_src / split / f"{seq_name}.wav", eigen_out / split / f"{seq_name}.wav", overwrite=args.overwrite)
            manifest["counts"]["audio_linked"] += 1
            frame_action = link_frames(starss_frames, frames_out, split, split, seq_name, 3, overwrite=args.overwrite)
            if frame_action == "missing":
                manifest["counts"]["frame_missing"] += 1
            else:
                manifest["counts"]["frame_links"] += 1

    with (out_root / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[ACS] Done -> {out_root}", flush=True)
    print(json.dumps(manifest["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
