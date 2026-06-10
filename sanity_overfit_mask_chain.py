#!/usr/bin/env python3
"""Tiny overfit check for the AV-SELD mask/fullmap training chain.

This script intentionally does not touch the formal training loop.  It fixes a
small set of positive frames, optionally disables GT-box jitter, and repeatedly
optimizes the localization losses to test whether the target/loss/gradient path
can overfit at all.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


IMG_W = 360
IMG_H = 180
N_CHANNELS = 12
N_ACOUSTIC = 9
NUM_CLASSES = 14


DEFAULT_ACS_ROOT = "/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426"
DEFAULT_CACHE_DIR = "/data/yishuoyang/av_seld_dataset_cache/dcase2026_task3_acs_iou_top100_fast_20260506"
DEFAULT_INIT = (
    "/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/"
    "formal_v5b_gtauxoff_acs120k_ddp2_fastcache_20260518_v5b_gtauxoff_g01_w4_b12_120k/"
    "energy_seg_best.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit a tiny fixed subset to sanity-check mask/fullmap losses.")
    parser.add_argument("--frames-base", default=os.environ.get("DCASE2026_FRAMES_BASE", f"{DEFAULT_ACS_ROOT}/frames_dev"))
    parser.add_argument("--labels-base", default=os.environ.get("DCASE2026_LABELS_BASE", f"{DEFAULT_ACS_ROOT}/labels_dev"))
    parser.add_argument("--mic-base", default=os.environ.get("DCASE2026_MIC_BASE", f"{DEFAULT_ACS_ROOT}/eigen_dev"))
    parser.add_argument("--cache-dir", default=os.environ.get("DCASE2026_DATASET_CACHE_DIR", DEFAULT_CACHE_DIR))
    parser.add_argument("--uplam-checkpoint", default=os.environ.get("DCASE2026_UPLAM_CHECKPOINT", "UpLAM.pth"))
    parser.add_argument("--init-checkpoint", default=os.environ.get("DCASE2026_INIT_CHECKPOINT", DEFAULT_INIT))
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--energy-dist-w", type=float, default=1.0)
    parser.add_argument("--energy-dist-gamma", type=float, default=1.0)
    parser.add_argument("--fullmap-dist-w", type=float, default=5.0)
    parser.add_argument("--fullmap-dist-gamma", type=float, default=1.0)
    parser.add_argument("--energy-iou-w", type=float, default=0.0)
    parser.add_argument("--energy-bce-w", type=float, default=0.0)
    parser.add_argument("--fullmap-iou-w", type=float, default=0.0)
    parser.add_argument("--fullmap-bce-w", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-scope", choices=["energy_heads", "energy_path", "all"], default="energy_path")
    parser.add_argument("--annotation-target-mode", choices=["sparse", "dense_eval"], default="sparse")
    parser.add_argument("--no-jitter", action="store_true", default=True)
    parser.add_argument(
        "--train-eval-behavior",
        action="store_true",
        help="Disable BN/dropout stochasticity during the tiny overfit steps while still computing training losses.",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--skip-pretrained", action="store_true", default=True)
    return parser.parse_args()


@contextlib.contextmanager
def eval_behavior_for_loss(model: nn.Module):
    modules = [
        m for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.Dropout, nn.Dropout2d, nn.Dropout3d))
    ]
    states = {m: m.training for m in modules}
    for module in modules:
        module.eval()
    try:
        yield
    finally:
        for module, state in states.items():
            module.train(state)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def target_to_device(target: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in target.items()
    }


def clone_target(target: dict) -> dict:
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in target.items()
    }


def prepare_rgb(image: torch.Tensor, device: torch.device) -> torch.Tensor:
    image = image.to(device, non_blocking=True)
    if image.dtype == torch.uint8:
        image = image.float().div_(255.0)
    else:
        image = image.float()
    if image.shape[-2:] != (IMG_H, IMG_W):
        image = F.interpolate(
            image.unsqueeze(0),
            size=(IMG_H, IMG_W),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    return image.contiguous()


def compute_priors(dataset, num_classes: int) -> np.ndarray:
    counts = np.zeros(max(1, num_classes - 1), dtype=np.float32)
    for cid, sample_indices in dataset.class_to_sample_indices.items():
        if 0 <= int(cid) < len(counts):
            counts[int(cid)] = float(len(sample_indices))
    if counts.sum() <= 0:
        counts.fill(1.0)
    return counts / counts.sum()


def select_positive_indices(dataset, n: int, seed: int) -> np.ndarray:
    positive = sorted({idx for indices in dataset.class_to_sample_indices.values() for idx in indices})
    if not positive:
        raise RuntimeError("No positive training frames found in dataset index.")
    rng = np.random.default_rng(seed)
    size = min(int(n), len(positive))
    selected = rng.choice(np.asarray(positive, dtype=np.int64), size=size, replace=False)
    return np.sort(selected)


def prepare_fixed_subset(dataset, acoustic_extractor, device: torch.device, selected_indices: np.ndarray):
    dataset.current_indices = selected_indices.copy()
    images = []
    targets = []
    metas = []
    raw_rgb = []
    raw_targets = []

    for idx in range(len(dataset.current_indices)):
        image, target, meta = dataset[idx]
        raw_rgb.append(image)
        raw_targets.append(target)
        metas.append(meta)

    acoustic = acoustic_extractor.get_frame_bands_batch(
        [meta["wav_path"] for meta in metas],
        [int(meta["frame_idx"]) for meta in metas],
        output_device=device,
    )
    for rgb, acc, target in zip(raw_rgb, acoustic, raw_targets):
        images.append(torch.cat([prepare_rgb(rgb, device), acc.to(device)], dim=0).contiguous())
        targets.append(target_to_device(target, device))

    return images, targets, metas


def summarize_targets(targets: list[dict]) -> dict:
    n_inst = sum(int(t["boxes"].shape[0]) for t in targets)
    box_ws = []
    box_hs = []
    inst_mask_frac = []
    full_mask_frac = []
    energy_max = []
    for target in targets:
        boxes = target["boxes"].detach().cpu()
        if boxes.numel() > 0:
            box_ws.extend((boxes[:, 2] - boxes[:, 0]).clamp(min=0).tolist())
            box_hs.extend((boxes[:, 3] - boxes[:, 1]).clamp(min=0).tolist())
            inst_mask_frac.extend(target["energy_masks"].float().flatten(1).mean(dim=1).detach().cpu().tolist())
            energy_max.extend(target["energy_maps"].flatten(1).amax(dim=1).detach().cpu().tolist())
        full_mask_frac.append(float(target["vmask"].float().mean().detach().cpu()))
    return {
        "frames": len(targets),
        "instances": n_inst,
        "box_w_mean": float(np.mean(box_ws)) if box_ws else 0.0,
        "box_h_mean": float(np.mean(box_hs)) if box_hs else 0.0,
        "inst_mask_frac_mean": float(np.mean(inst_mask_frac)) if inst_mask_frac else 0.0,
        "full_mask_frac_mean": float(np.mean(full_mask_frac)) if full_mask_frac else 0.0,
        "energy_max_mean": float(np.mean(energy_max)) if energy_max else 0.0,
    }


def set_train_scope(model: nn.Module, scope: str) -> int:
    if scope == "all":
        for param in model.parameters():
            param.requires_grad = True
    else:
        for param in model.parameters():
            param.requires_grad = False
        modules = [model.energy_head, model.energy_decoder]
        if scope == "energy_path":
            modules.extend([model.audio_backbone, model.fpn_fusion])
            if getattr(model, "resnet_conformer", None) is not None:
                modules.append(model.resnet_conformer)
            modules.append(model.det.backbone.fpn)
        for module in modules:
            for param in module.parameters():
                param.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def reduce_loss_dict(loss_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.mean() if isinstance(value, torch.Tensor) and value.ndim > 0 else value for key, value in loss_dict.items()}


def loss_to_float(loss_dict: dict[str, torch.Tensor]) -> dict[str, float]:
    return {key: float(value.detach().cpu()) for key, value in loss_dict.items()}


def run_eval_loss(model: nn.Module, images: list[torch.Tensor], targets: list[dict], batch_size: int) -> dict[str, float]:
    sums = defaultdict(float)
    count = 0
    model.train()
    with torch.no_grad(), eval_behavior_for_loss(model):
        for start in range(0, len(images), batch_size):
            batch_images = images[start:start + batch_size]
            batch_targets = [clone_target(t) for t in targets[start:start + batch_size]]
            loss_dict = reduce_loss_dict(model(batch_images, batch_targets))
            loss_dict["total"] = sum(loss_dict.values())
            vals = loss_to_float(loss_dict)
            for key, value in vals.items():
                sums[key] += value
            count += 1
    return {key: value / max(count, 1) for key, value in sums.items()}


def main() -> None:
    args = parse_args()
    if args.skip_pretrained:
        os.environ.setdefault("AV_SELD_SKIP_TORCHVISION_PRETRAINED", "1")
    os.environ["DCASE2026_DATASET_CACHE_DIR"] = args.cache_dir

    from acoustic_features import AcousticFeatureExtractor
    from model import EnergyInstanceModel, EnergySegDataset, get_sequence_infos

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir or Path("experiments") / f"sanity_mask_chain_overfit_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SANITY] out_dir={out_dir.resolve()}")
    print(f"[SANITY] device={device} seed={args.seed} frames={args.num_frames} batch={args.batch_size} steps={args.steps}")
    print(f"[SANITY] labels={args.labels_base}")
    print(f"[SANITY] frames={args.frames_base}")
    print(f"[SANITY] mic={args.mic_base}")
    print(f"[SANITY] init={args.init_checkpoint or 'none'}")

    train_infos = get_sequence_infos("train", args.labels_base, args.frames_base)
    if not train_infos:
        raise FileNotFoundError(f"No train sequences found in {args.labels_base}")

    dataset = EnergySegDataset(
        sequence_infos=train_infos,
        frames_base=args.frames_base,
        mic_base=args.mic_base,
        acoustic_extractor=None,
        frames_per_epoch=None,
        img_w=IMG_W,
        img_h=IMG_H,
        dist_norm=500.0,
        cache_max_size=0,
        augmentor=None,
        gpu_rgb_pipeline=True,
        return_meta=True,
        annotation_target_mode=args.annotation_target_mode,
    )
    selected_indices = select_positive_indices(dataset, args.num_frames, args.seed)
    priors = compute_priors(dataset, NUM_CLASSES)

    acoustic_extractor = AcousticFeatureExtractor(
        uplam_checkpoint=args.uplam_checkpoint,
        device=device,
        num_bands=N_ACOUSTIC,
        result_cache_size=max(32, args.num_frames * 2),
        fast_precision=True,
    )
    images, targets, metas = prepare_fixed_subset(dataset, acoustic_extractor, device, selected_indices)
    target_summary = summarize_targets(targets)
    print("[SANITY] target_summary=" + json.dumps(target_summary, ensure_ascii=False, sort_keys=True))
    print("[SANITY] selected_frames=" + ", ".join(f"{m['seq_name']}:{m['frame_idx']}" for m in metas[:20]))

    model = EnergyInstanceModel(
        num_classes=NUM_CLASSES,
        n_channels=N_CHANNELS,
        img_w=IMG_W,
        img_h=IMG_H,
        energy_annot_w=25.0,
        fullmap_annot_w=120.0,
        det_fusion_mode="hybrid",
        fusion_scale_init=-4.0,
        roi_fg_class_priors=priors,
        roi_fg_class_weights=np.ones(NUM_CLASSES - 1, dtype=np.float32),
        roi_bg_loss_weight=1.0,
        roi_logit_adj_tau=0.0,
        roi_infer_logit_adj_tau=0.0,
        roi_label_smoothing=0.02,
        roi_cls_loss_weight=0.0,
        roi_gt_aux_loss_weight=0.0,
        energy_mask_loss_weight=3.0,
        fullmap_loss_weight=70.0,
        distance_loss_weight=0.0,
        energy_mask_iou_w=args.energy_iou_w,
        energy_mask_bce_w=args.energy_bce_w,
        energy_mask_bce_pos_w=12.0,
        energy_dist_w=args.energy_dist_w,
        energy_dist_gamma=args.energy_dist_gamma,
        fullmap_dist_w=args.fullmap_dist_w,
        fullmap_dist_gamma=args.fullmap_dist_gamma,
        fullmap_mask_iou_w=args.fullmap_iou_w,
        fullmap_mask_bce_w=args.fullmap_bce_w,
        fullmap_mask_bce_pos_w=16.0,
        det_loss_weight=0.0,
        use_roi_cmaf=True,
        roi_cmaf_scale_init=-3.0,
        use_resnet_conformer=True,
        resnet_conformer_layers=2,
        resnet_conformer_ffn_dim=1024,
        resnet_conformer_kernel_size=31,
        resnet_conformer_dropout=0.10,
        resnet_conformer_scale_init=-4.0,
        resnet_conformer_target="roi",
    ).to(device)

    if args.no_jitter:
        model._jitter_boxes = lambda boxes, img_h, img_w, jitter_frac=0.1: boxes
        print("[SANITY] GT-box jitter disabled inside this process.")

    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        loaded = model.load_state_dict(state, strict=False)
        print(f"[SANITY] loaded init checkpoint missing={len(loaded.missing_keys)} unexpected={len(loaded.unexpected_keys)}")

    n_trainable = set_train_scope(model, args.train_scope)
    print(f"[SANITY] train_scope={args.train_scope} trainable_params={n_trainable / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    config = vars(args).copy()
    config.update(
        {
            "selected_real_indices": selected_indices.tolist(),
            "selected_frames": [{"seq_name": m["seq_name"], "frame_idx": int(m["frame_idx"])} for m in metas],
            "target_summary": target_summary,
            "trainable_params": n_trainable,
        }
    )
    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    metrics_path = out_dir / "loss_steps.tsv"
    fieldnames = [
        "step", "split", "total", "loss_energy_mask", "loss_energy_iou",
        "loss_fullmap", "loss_mask_bce", "loss_fullmap_iou", "loss_fullmap_bce",
        "loss_energy_dist", "loss_fullmap_dist",
        "loss_distance", "loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg",
    ]
    with open(metrics_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()

        initial = run_eval_loss(model, images, targets, args.batch_size)
        row = {"step": 0, "split": "fixed_eval", **initial}
        writer.writerow({key: row.get(key, "") for key in fieldnames})
        fh.flush()
        print("[SANITY] step=0 fixed_eval " + " ".join(f"{k}={initial[k]:.4f}" for k in sorted(initial)))

        rng = np.random.default_rng(args.seed + 17)
        for step in range(1, args.steps + 1):
            model.train()
            batch_idx = rng.choice(len(images), size=min(args.batch_size, len(images)), replace=len(images) < args.batch_size)
            batch_images = [images[int(i)] for i in batch_idx]
            batch_targets = [clone_target(targets[int(i)]) for i in batch_idx]

            optimizer.zero_grad(set_to_none=True)
            behavior_ctx = eval_behavior_for_loss(model) if args.train_eval_behavior else contextlib.nullcontext()
            with behavior_ctx:
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    loss_dict = reduce_loss_dict(model(batch_images, batch_targets))
                    total = sum(loss_dict.values())
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0))
            scaler.step(optimizer)
            scaler.update()

            train_vals = loss_to_float({**loss_dict, "total": total})
            row = {"step": step, "split": "train_batch", **train_vals}
            writer.writerow({key: row.get(key, "") for key in fieldnames})

            if step % max(args.eval_every, 1) == 0 or step == args.steps:
                eval_vals = run_eval_loss(model, images, targets, args.batch_size)
                row = {"step": step, "split": "fixed_eval", **eval_vals}
                writer.writerow({key: row.get(key, "") for key in fieldnames})
                fh.flush()
                print(
                    f"[SANITY] step={step} grad={grad_norm:.3f} "
                    + " ".join(f"{k}={eval_vals[k]:.4f}" for k in sorted(eval_vals))
                )

    torch.save(model.state_dict(), out_dir / "overfit_last.pth")
    print(f"[SANITY] done metrics={metrics_path.resolve()}")


if __name__ == "__main__":
    main()
