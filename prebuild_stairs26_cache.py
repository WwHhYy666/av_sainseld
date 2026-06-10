#!/usr/bin/env python3
"""Prebuild STAIRS26 dataset SQLite caches before launching DDP training.

DDP ranks may race when the annotation cache does not exist yet. Running this
single-process helper first makes the subsequent multi-GPU launch deterministic.
"""

from __future__ import annotations

import argparse

from baseline_paths import FRAMES_BASE, LABELS_BASE, MIC_BASE
from model import EnergySegDataset, get_sequence_infos


def main() -> None:
    parser = argparse.ArgumentParser(description="Prebuild STAIRS26 annotation caches.")
    parser.add_argument("--train-split-keyword", default="train")
    parser.add_argument("--val-split-keyword", default="test")
    parser.add_argument("--val-frames-per-epoch", type=int, default=30000)
    parser.add_argument("--fixed-val-subset", action="store_true")
    parser.add_argument("--val-subset-seed", type=int, default=20260426)
    args = parser.parse_args()

    print(f"[PREBUILD] labels_base={LABELS_BASE}", flush=True)
    print(f"[PREBUILD] frames_base={FRAMES_BASE}", flush=True)
    print(f"[PREBUILD] mic_base={MIC_BASE}", flush=True)

    train_infos = get_sequence_infos(args.train_split_keyword, LABELS_BASE, FRAMES_BASE)
    val_infos = get_sequence_infos(args.val_split_keyword, LABELS_BASE, FRAMES_BASE)
    print(
        f"[PREBUILD] train_sequences={len(train_infos)} | val_sequences={len(val_infos)}",
        flush=True,
    )

    EnergySegDataset(
        sequence_infos=train_infos,
        frames_base=FRAMES_BASE,
        mic_base=MIC_BASE,
        acoustic_extractor=None,
        frames_per_epoch=None,
        cache_max_size=1,
        gpu_rgb_pipeline=True,
    )
    EnergySegDataset(
        sequence_infos=val_infos,
        frames_base=FRAMES_BASE,
        mic_base=MIC_BASE,
        acoustic_extractor=None,
        frames_per_epoch=args.val_frames_per_epoch,
        cache_max_size=1,
        gpu_rgb_pipeline=True,
        fixed_subset=args.fixed_val_subset,
        subset_seed=args.val_subset_seed,
    )
    print("[PREBUILD] done", flush=True)


if __name__ == "__main__":
    main()
