# DCASE 2026 Task 3 — Semantic Acoustic Imaging for SELD: Baseline System

Multimodal instance segmentation pipeline for the [DCASE 2026 Task 3](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes) challenge. The system fuses RGB equirectangular frames with spatial audio to produce per-instance segmentation masks, acoustic energy fields, and source distance estimates on a 360×180 canvas at 10 FPS.

## Packaged Final System

This repository is the curated `av_sai_seld` package extracted from
`/home/yishuoyang/AV-SELD`. The selected system is the best full-inference /
full-evaluation result found in the source project:

- System: `v14_raw`
- Experiment: `formal_v14_weakclass_expert_20260605_080352_v14_weak_water_bell_g6_b1`
- Checkpoint: `experiments/formal_v14_weakclass_expert_20260605_080352_v14_weak_water_bell_g6_b1/energy_seg_best.pth`
- Best copied metrics: macro mAP `0.175800165`, micro mAP `0.166725192`, macro AP50 `0.203942012`
- Full copied report: `artifacts/eval_best_v14_raw/summary.tsv`

Recommended entry points:

```bash
conda activate av_sai_seld
cd /home/dcase_task3/code/why_challenge/dcase2026/task3/track2/av_sai_seld

# Train the v14 weak-class expert from the included v12 checkpoint.
CUDA_VISIBLE_DEVICES=0 bash scripts_best_v14/train_best_v14_from_included_v12.sh

# Run full inference and evaluation with the included v14 checkpoint.
GPUS_CSV=0 bash scripts_best_v14/run_best_v14_raw_full_inference_eval.sh

# Evaluate an existing prediction directory.
bash scripts_best_v14/evaluate_prediction_dir.sh /path/to/merged_preds
```

Dataset and augmentation details are in `DATASET.md`. Environment details are
in `ENVIRONMENT.md`; reproduction commands and selected metrics are in
`REPRODUCTION.md`.

Related project notes:

- `MAP_DIAGNOSIS.md`: diagnosis of the original low-mAP baseline
- `README_IMPROVEMENT_HISTORY.md`: full iteration log from the original baseline to the current GT-aux / class-aware-gate variants

## How It Works

4-channel audio (tetrahedral mic array) is upsampled by [**UpLAM**](https://ccrma.stanford.edu/~iran/papers/Roman_et_al_WASPAA_2025.pdf) — a self-supervised complex-valued deep back-projection network — into a 9-band equirectangular acoustic feature map. Each sample is a 12-channel tensor: 3 RGB channels plus 9 acoustic channels. `EnergyInstanceModel` splits this tensor into an RGB Mask R-CNN stream and an acoustic FPN stream, then fuses them through FPN-level and ROI-level cross-modal blocks. Its task heads predict:

1. **Energy masks** — 28×28 per-instance acoustic energy grids (sparsified to top-K peaks at export)
2. **Full-image energy maps** — global 360×180 energy fields
3. **Source distance** — scalar range regression from RoI-pooled features

A frame-level `InstanceTracker` links detections across time via IoU-constrained Hungarian assignment, applies score decay during coasting, and suppresses short-lived spurious tracks.

The packaged v14 entrypoints are audiovisual: RGB frames and acoustic features are both loaded and used. There is no maintained `--audio_only` training or inference switch in the current code.

---

## Repository Structure

```text
.
├── model.py                # EnergyInstanceModel, InstanceTracker, dataset utilities
├── acoustic_features.py    # AcousticFeatureExtractor (UpLAM wrapper)
├── train.py                # Training loop
├── run_inference.py        # Batch inference → submission JSON files
├── evaluate.py             # Evaluation: Mask mAP, Pearson r, RDE
├── UpLAM.pth               # Pre-trained UpLAM checkpoint (place here or set path)
└── experiments/            # Created automatically during training
    └── <run_name>/
        ├── energy_seg_best.pth
        ├── train.log
        ├── inference.log
        ├── eval_summary.txt
        └── inference_outputs/
            └── <seq_name>_inference.json
```

---

## Setup

### Requirements
- Python 3.10.19
- CUDA-capable GPU (baseline developed on A100-40GB; batch size defaults assume this)
- FFmpeg (for frame extraction)
- [STARSS23 dataset](https://zenodo.org/records/7880637) + [STAIRS26 labels](https://doi.org/10.5281/zenodo.18171005)

### Environment

```bash
conda activate av_sai_seld
```

The prepared environment is registered at
`/home/dcase_task3/miniconda3/envs/av_sai_seld`. See `ENVIRONMENT.md` for the
exact package versions and the reason this environment is linked to the
original environment used to produce the copied results.

### Paths

Paths are now centralized in `baseline_paths.py` and can be overridden with environment variables:

```bash
export DCASE2026_STARSS23_ROOT="${PWD}/data_dcase2023_task3"
export DCASE2026_STAIRS26_ROOT="${PWD}/data_links/STAIRS26"
export DCASE2026_FRAMES_BASE="${DCASE2026_STAIRS26_ROOT}/frames_dev"
export DCASE2026_LABELS_BASE="${DCASE2026_STAIRS26_ROOT}/labels_dev"
export DCASE2026_MIC_BASE="${DCASE2026_STAIRS26_ROOT}/eigen_dev"
export DCASE2026_UPLAM_CHECKPOINT="${PWD}/UpLAM.pth"
```

Local defaults in this repo already point to the relative paths above. The
symlinks target `/home/dcase_task3/data/why/STARSS23` and
`/home/dcase_task3/data/why/STAIRS26`.

`MIC_BASE` is still named after the original 4-channel baseline, but the current code also supports `STAIRS26/eigen_dev` directly by selecting the sparse 4-channel subset used by UpLAM from the 32-channel Eigenmike recordings.

---

## Data Preparation

### Expected Directory Layout

```text
STAIRS26/
├── labels_dev/                 # STAIRS26 JSON annotation files
│   ├── dev-train-sony/
│   ├── dev-train-tau/
│   ├── dev-test-sony/
│   └── dev-test-tau/
└── eigen_dev/                  # 32-channel WAV files, 24 kHz
    ├── dev-train-sony/
    ├── dev-train-tau/
    ├── dev-test-sony/
    └── dev-test-tau/

data_dcase2023_task3/
└── frames_dev/
    ├── dev-train-sony/
    ├── dev-train-tau/
    ├── dev-test-sony/
    └── dev-test-tau/
```

The loader accepts either of these frame layouts:

1. Standard DCASE 2026 layout: `frames_dev/<split>/<seq>/<seq>_0000.png`
2. Existing AV-SELD layout: `frames_dev/<split>/3/<seq>.mp4/00000.jpg`

Both are interpreted with zero-based frame indexing to match `metadata_frame_index`.

### Extracting Frames

Place raw STARSS23 videos under `STARSS23/video_dev/`, then from inside `STARSS23/` run:

```bash
find video_dev -type f -name "*.mp4" -exec bash -c '
  rel="${1#video_dev/}"
  base="$(basename "$rel" .mp4)"
  outdir="frames_dev/$(dirname "$rel")/$base"
  mkdir -p "$outdir"
  ffmpeg -hide_banner -loglevel error -i "$1" \
    -vf "fps=10,scale=360:180" \
    -start_number 0 \
    "$outdir/${base}_%04d.png"
' _ {} \;
```

*Note: The `-start_number 0` flag is critical. It ensures the first extracted frame is `_0000.png`. Without it, FFmpeg defaults to `_0001.png`, causing frame 0 to fall back to synthetic noise in the data loader.*

---

## Training

```bash
python train.py --exp_name my_run
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--exp_name` | **required** | Name for the experiment directory under `experiments/` |
| `--split` | `train` | Dataset split to train on |
| `--num_classes` | `14` | 13 sound classes + background |
| `--batch_size` | `4` | Sequences per batch |
| `--num_workers` | auto | DataLoader workers (capped at 16, 1 core reserved) |

Checkpoints are saved to `experiments/<exp_name>/energy_seg_best.pth` whenever validation loss improves. Training logs are written to `experiments/<exp_name>/train.log`.

---

## Inference

Runs the trained model on all sequences in a dataset split and writes one submission-format JSON file per sequence.

```bash
python run_inference.py --exp_dir experiments/my_run
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--exp_dir` | **required** | Path to the experiment directory |
| `--checkpoint` | `<exp_dir>/energy_seg_best.pth` | Override checkpoint path |
| `--split` | `test` | Dataset split to run on |
| `--num_seqs` | all | Randomly sample N sequences (useful for debugging) |
| `--seed` | `42` | RNG seed for sequence sampling |
| `--batch_size` | `32` | Frames per forward pass |

### Filtering Pipeline

Detections pass through five sequential stages before export:

| Stage | Argument | Default | Effect |
|---|---|---|---|
| 1. Score threshold | `--score_thr` | `0.35` | Drop low-confidence detections |
| 2. Per-class NMS | `--nms_iou_thr` | `0.30` | Remove spatially redundant boxes |
| 3. Per-frame class cap | `--max_dets_per_class` | `3` | At most N detections per class per frame |
| 4. Track confirmation | `--min_hits` | `2` | Only export tracks seen ≥ N frames |
| 5. Energy sparsification | `--energy_top_k` | `100` | Export top-K energy points per detection |

### Tracker Arguments

| Argument | Default | Description |
|---|---|---|
| `--iou_thr` | `0.3` | Minimum IoU to associate a detection to an existing track |
| `--max_age` | `5` | Frames a track can coast (no detection) before deletion |
| `--coast_decay` | `0.9` | Score multiplier applied per coasting frame |

### Output

Results are written to `experiments/<exp_dir>/inference_outputs/<seq_name>_inference.json` in the DCASE 2026 Task 3 submission format. A summary of per-sequence track counts and throughput (fps) is printed to stdout and to `experiments/<exp_dir>/inference.log`.

---

## Evaluation

Computes Mask mAP, Pearson *r*, and Relative Distance Error against the STAIRS26 ground-truth annotations. Both ground-truth and prediction segmentations are rendered into continuous 360×180 energy maps through a spherical Gaussian kernel ($\sigma = 6^\circ$) before any metric is computed, making the evaluator equally valid for dense polygon and sparse peak representations.

```bash
python evaluate.py --exp_dir experiments/my_run
```

| Argument | Default | Description |
|---|---|---|
| `--exp_dir` | **required** | Experiment directory containing `inference_outputs/` |
| `--gt_root` | `LABELS_BASE` | Root directory of ground-truth JSON annotations |
| `--split` | `test` | Split to evaluate against |
| `--sigma` | `6.0` | Gaussian kernel standard deviation in degrees of arc |
| `--energy_thr` | `0.10` | Binary mask threshold as a fraction of peak energy |

### Metrics

- **Mask mAP (IoU 0.50:0.95)** — Primary ranking metric; simultaneously penalizes missed detections, false positives, mislocalization, and poor energy reconstruction.
- **Mask AP50** — mAP at IoU ≥ 0.50 only.
- **Pearson *r*** — Energy field shape fidelity over spatially matched pairs, macro-averaged across classes.
- **RDE (%)** — Mean absolute percentage error of predicted vs. reference source distance, macro-averaged across classes.

Matching uses the Hungarian algorithm with a 20° great-circle angular threshold. Cross-class matches are strictly rejected. Results are printed to stdout and saved to `experiments/<exp_dir>/eval_summary.txt`.

---

## Citation

If you use this system or components of its architecture, please cite the following:

**Baseline Architecture (UpLAM):**
```bibtex
@inproceedings{roman2025latent,
  title={Latent Acoustic Mapping for Direction of Arrival Estimation: A Self-Supervised Approach},
  author={Roman, Adrian S and Roman, Iran R and Bello, Juan P},
  booktitle={2025 IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA)},
  pages={1--5},
  year={2025},
  organization={IEEE},
  url={[https://ccrma.stanford.edu/~iran/papers/Roman_et_al_WASPAA_2025.pdf](https://ccrma.stanford.edu/~iran/papers/Roman_et_al_WASPAA_2025.pdf)}
}
```

**Backbone Network (Mask R-CNN):**
```bibtex
@inproceedings{he2017mask,
  title={Mask {R-CNN}},
  author={He, Kaiming and Gkioxari, Georgia and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  pages={2961--2969},
  year={2017}
}
```
