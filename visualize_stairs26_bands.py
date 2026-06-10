#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from acoustic_features import AcousticFeatureExtractor, wav_path_from_seq_dir
from baseline_paths import MIC_BASE, UPLAM_CHECKPOINT


def infer_split_and_seq(json_path: Path):
    split_name = json_path.parent.name
    seq_name = json_path.stem.replace("_std", "")
    return split_name, seq_name


def find_frame_seq_dir(frames_root: Path, split_name: str, seq_name: str) -> Path:
    candidates = [
        frames_root / split_name / seq_name,
        frames_root / split_name / "3" / f"{seq_name}.mp4",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(f"Could not find frame directory for {split_name}/{seq_name}")


def save_band_grid(output_path: Path, bands: np.ndarray, seq_name: str, frame_idx: int):
    vmax = float(max(1e-6, bands.max()))
    fig, axes = plt.subplots(3, 3, figsize=(15, 8), dpi=180, constrained_layout=True)
    axes = axes.flatten()

    for i in range(9):
        ax = axes[i]
        band = bands[i]
        im = ax.imshow(band, cmap="inferno", vmin=0.0, vmax=vmax)
        ax.set_title(f"Band {i + 1} | peak={band.max():.3f}", fontsize=10)
        ax.set_xlabel("Azimuth")
        ax.set_ylabel("Elevation")

    fig.suptitle(
        f"{seq_name} | frame {frame_idx} | 9-channel acoustic feature maps",
        fontsize=14,
        y=0.98,
    )
    cbar = fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02)
    cbar.set_label("Normalized acoustic energy")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize the 9 acoustic feature channels for one STAIRS26 frame.")
    parser.add_argument("--json-path", required=True)
    parser.add_argument("--frames-root", required=True)
    parser.add_argument("--frame-idx", type=int, default=10)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mic-base", default=MIC_BASE)
    parser.add_argument("--uplam-checkpoint", default=UPLAM_CHECKPOINT)
    args = parser.parse_args()

    json_path = Path(args.json_path)
    frames_root = Path(args.frames_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_name, seq_name = infer_split_and_seq(json_path)
    seq_dir = find_frame_seq_dir(frames_root, split_name, seq_name)
    wav_path = wav_path_from_seq_dir(str(seq_dir), str(frames_root), args.mic_base)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = AcousticFeatureExtractor(
        uplam_checkpoint=args.uplam_checkpoint,
        device=device,
        num_bands=9,
        result_cache_size=4,
    )

    bands = extractor.get_frame_bands(wav_path, args.frame_idx).cpu().numpy()

    prefix = f"{seq_name}_frame{args.frame_idx:04d}"
    grid_path = out_dir / f"{prefix}_acoustic_bands.png"
    summary_path = out_dir / f"{prefix}_acoustic_bands_summary.json"

    save_band_grid(grid_path, bands, seq_name, args.frame_idx)

    summary = {
        "json_path": str(json_path),
        "sequence_name": seq_name,
        "split_name": split_name,
        "frame_idx": args.frame_idx,
        "frame_seq_dir": str(seq_dir),
        "wav_path": str(wav_path),
        "device": str(device),
        "band_peaks": [float(b.max()) for b in bands],
        "band_means": [float(b.mean()) for b in bands],
        "output": str(grid_path),
    }
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
