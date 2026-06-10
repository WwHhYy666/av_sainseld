#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageColor, ImageDraw


IMG_W = 360
IMG_H = 180

CLASS_NAMES = {
    0: "Female speech",
    1: "Male speech",
    2: "Clapping",
    3: "Telephone",
    4: "Laughter",
    5: "Domestic sounds",
    6: "Walk/footsteps",
    7: "Door",
    8: "Music",
    9: "Musical instrument",
    10: "Water tap",
    11: "Bell",
    12: "Knock",
}

PALETTE = [
    "#ff6b6b",
    "#4dabf7",
    "#ffd43b",
    "#69db7c",
    "#b197fc",
    "#ffa94d",
    "#f06595",
    "#66d9e8",
]


def load_frame_annotations(json_path: Path, frame_idx: int):
    with json_path.open() as f:
        annotations = json.load(f)["annotations"]
    return [ann for ann in annotations if int(ann["metadata_frame_index"]) == frame_idx]


def build_energy_maps(frame_annotations):
    combined = np.zeros((IMG_H, IMG_W), dtype=np.float32)
    objects = []
    for ann in frame_annotations:
        energy = np.zeros((IMG_H, IMG_W), dtype=np.float32)
        xs, ys = [], []
        for sub in ann.get("segmentation", []):
            for triplet in sub:
                x, y, v = triplet
                xi = int(round(float(x)))
                yi = int(round(float(y)))
                if 0 <= xi < IMG_W and 0 <= yi < IMG_H:
                    energy[yi, xi] = max(energy[yi, xi], float(v))
                    combined[yi, xi] = max(combined[yi, xi], float(v))
                    xs.append(xi)
                    ys.append(yi)
        if not xs:
            continue
        objects.append(
            {
                "instance_id": int(ann["instance_id"]),
                "category_id": int(ann["category_id"]),
                "category_name": CLASS_NAMES.get(int(ann["category_id"]), f"class-{ann['category_id']}"),
                "distance_cm": float(ann["distance"]),
                "energy_map": energy,
                "bbox": (min(xs), min(ys), max(xs), max(ys)),
                "peak_amp": float(energy.max()),
                "num_pixels": int(np.count_nonzero(energy)),
            }
        )
    return combined, objects


def save_energy_map(output_path: Path, energy_map: np.ndarray, objects, title: str):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    im = ax.imshow(energy_map, cmap="inferno", vmin=0.0, vmax=max(1e-6, float(energy_map.max())))
    ax.set_title(title)
    ax.set_xlabel("Azimuth Pixels (0..359)")
    ax.set_ylabel("Elevation Pixels (0..179)")
    for idx, obj in enumerate(objects):
        x0, y0, x1, y1 = obj["bbox"]
        color = PALETTE[idx % len(PALETTE)]
        rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(
            x0,
            max(0, y0 - 3),
            f"{obj['category_name']} | {obj['distance_cm']:.0f} cm",
            color=color,
            fontsize=7,
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 1},
        )
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Normalized acoustic energy")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def make_overlay(frame_image: Image.Image, energy_map: np.ndarray, objects):
    overlay_size = frame_image.size

    normalized = energy_map.copy()
    max_val = float(normalized.max())
    if max_val > 0:
        normalized /= max_val

    heat = matplotlib.colormaps["inferno"](normalized)[..., :3]
    heat_img = Image.fromarray(np.uint8(heat * 255), mode="RGB").resize(overlay_size, Image.Resampling.BILINEAR)

    frame_rgba = frame_image.convert("RGBA")
    heat_rgba = heat_img.convert("RGBA")

    alpha = Image.fromarray(np.uint8(np.clip(normalized * 210, 0, 210)), mode="L").resize(
        overlay_size, Image.Resampling.BILINEAR
    )
    heat_rgba.putalpha(alpha)
    blended = Image.alpha_composite(frame_rgba, heat_rgba)

    draw = ImageDraw.Draw(blended)
    scale_x = overlay_size[0] / IMG_W
    scale_y = overlay_size[1] / IMG_H
    for idx, obj in enumerate(objects):
        x0, y0, x1, y1 = obj["bbox"]
        color = ImageColor.getrgb(PALETTE[idx % len(PALETTE)])
        box = [x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y]
        draw.rectangle(box, outline=color, width=3)
        text = f"{obj['category_name']} | {obj['distance_cm']:.0f} cm | peak {obj['peak_amp']:.2f}"
        tx = box[0] + 4
        ty = max(2, box[1] - 16)
        draw.rectangle([tx - 2, ty - 2, tx + 8 * len(text) * 0.62, ty + 14], fill=(0, 0, 0, 160))
        draw.text((tx, ty), text, fill=color)

    return blended.convert("RGB")


def make_triptych(frame_image: Image.Image, heatmap_path: Path, overlay_image: Image.Image):
    heat_img = Image.open(heatmap_path).convert("RGB")
    h = frame_image.height
    target_h = max(h, heat_img.height, overlay_image.height)

    def fit_height(img):
        if img.height == target_h:
            return img
        target_w = int(round(img.width * target_h / img.height))
        return img.resize((target_w, target_h), Image.Resampling.BILINEAR)

    left = fit_height(frame_image.convert("RGB"))
    mid = fit_height(heat_img)
    right = fit_height(overlay_image)

    canvas = Image.new("RGB", (left.width + mid.width + right.width, target_h), color=(18, 18, 18))
    x = 0
    for img in (left, mid, right):
        canvas.paste(img, (x, 0))
        x += img.width
    return canvas


def find_frame_path(frames_root: Path, split_name: str, seq_name: str, frame_idx: int) -> Path:
    candidates = [
        frames_root / split_name / seq_name / f"{seq_name}_{frame_idx:04d}.png",
        frames_root / split_name / "3" / f"{seq_name}.mp4" / f"{frame_idx:05d}.jpg",
        frames_root / split_name / "3" / f"{seq_name}.mp4" / f"{frame_idx:04d}.jpg",
        frames_root / split_name / "4" / f"{seq_name}.mp4" / f"{frame_idx:05d}.jpg",
        frames_root / split_name / "4" / f"{seq_name}.mp4" / f"{frame_idx:04d}.jpg",
        frames_root / split_name / "6" / f"{seq_name}.mp4" / f"{frame_idx:05d}.jpg",
        frames_root / split_name / "6" / f"{seq_name}.mp4" / f"{frame_idx:04d}.jpg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find a frame for {split_name}/{seq_name} frame {frame_idx}")


def infer_split_and_seq(json_path: Path):
    split_name = json_path.parent.name
    seq_name = json_path.stem.replace("_std", "")
    return split_name, seq_name


def main():
    parser = argparse.ArgumentParser(description="Visualize one STAIRS26 frame as energy map and video overlay.")
    parser.add_argument("--json-path", required=True)
    parser.add_argument("--frames-root", required=True)
    parser.add_argument("--frame-idx", type=int, default=10)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    json_path = Path(args.json_path)
    frames_root = Path(args.frames_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_name, seq_name = infer_split_and_seq(json_path)
    frame_annotations = load_frame_annotations(json_path, args.frame_idx)
    if not frame_annotations:
        raise ValueError(f"No annotations found in {json_path} for frame {args.frame_idx}")

    energy_map, objects = build_energy_maps(frame_annotations)
    frame_path = find_frame_path(frames_root, split_name, seq_name, args.frame_idx)
    frame_image = Image.open(frame_path).convert("RGB")

    prefix = f"{seq_name}_frame{args.frame_idx:04d}"
    heatmap_path = out_dir / f"{prefix}_energy_map.png"
    overlay_path = out_dir / f"{prefix}_overlay.png"
    triptych_path = out_dir / f"{prefix}_triptych.png"
    summary_path = out_dir / f"{prefix}_summary.json"

    save_energy_map(
        heatmap_path,
        energy_map,
        objects,
        title=f"{seq_name} | frame {args.frame_idx} | {len(objects)} labeled sound objects",
    )
    overlay_image = make_overlay(frame_image, energy_map, objects)
    overlay_image.save(overlay_path)
    make_triptych(frame_image, heatmap_path, overlay_image).save(triptych_path)

    summary = {
        "json_path": str(json_path),
        "frame_path": str(frame_path),
        "frame_idx": args.frame_idx,
        "split_name": split_name,
        "sequence_name": seq_name,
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

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
