# AV-SAI-SELD v14 Raw Best Reproduction

This directory packages the best full-inference/full-evaluation system found under `/home/yishuoyang/AV-SELD` as of 2026-06-09.

## Selected System

- Best full result: `v14_raw`
- Original source experiment: `formal_v14_weakclass_expert_20260605_080352_v14_weak_water_bell_g6_b1`
- Packaged checkpoint: `experiments/formal_v14_weakclass_expert_20260605_080352_v14_weak_water_bell_g6_b1/energy_seg_best.pth`
- Original full-eval summary copied to: `artifacts/eval_best_v14_raw/summary.tsv`

Best copied metrics:

```text
macro_mAP       0.175800165
micro_mAP       0.166725192
macro_AP50      0.203942012
macro_AP75      0.006647130
macro_pearson_r 0.602049023
```

## Dataset

The actual dataset media is not copied. This package now includes the original
STARSS23 list files and local symlinks:

```bash
export DCASE2026_STARSS23_ROOT=$PWD/data_dcase2023_task3
export DCASE2026_STAIRS26_ROOT=$PWD/data_links/STAIRS26
export DCASE2026_FRAMES_BASE=$PWD/data_links/STAIRS26/frames_dev
export DCASE2026_LABELS_BASE=$PWD/data_links/STAIRS26/labels_dev
export DCASE2026_MIC_BASE=$PWD/data_links/STAIRS26/eigen_dev
export DCASE2026_DATASET_CACHE_DIR=$PWD/.cache/dataset
```

The full v14 training recipe requires the offline ACS augmented STAIRS26 train
splits. The training wrapper expects:

```bash
export DCASE2026_ACS_ROOT=/home/dcase_task3/data/why/STAIRS26_ACS_20260426
```

On this machine that path is a symlink to the original generated ACS dataset.
If a fresh local ACS dataset is needed, run:

```bash
bash scripts_best_v14/prepare_local_acs_dataset.sh
```

See `DATASET.md` for the label comparison and augmentation audit.

## Environment

Use the prepared conda environment:

```bash
conda activate av_sai_seld
```

The wrapper scripts set `PYTHON_BIN` to `/home/dcase_task3/miniconda3/envs/av_sai_seld/bin/python` by default. Override it if needed:

```bash
export PYTHON_BIN=/path/to/python
```

## Train v14 From Packaged v12 Checkpoint

The best v14 system is a fine-tuned weak-class expert, not a random-initialized model. It starts from the packaged v12 checkpoint:

```bash
cd /home/dcase_task3/code/why_challenge/dcase2026/task3/track2/av_sai_seld
CUDA_VISIBLE_DEVICES=0 bash scripts_best_v14/train_best_v14_from_included_v12.sh
```

## Full Inference And Evaluation

This reproduces the best raw-v14 full test inference and evaluation path:

```bash
cd /home/dcase_task3/code/why_challenge/dcase2026/task3/track2/av_sai_seld
GPUS_CSV=0 bash scripts_best_v14/run_best_v14_raw_full_inference_eval.sh
```

For multiple GPUs:

```bash
GPUS_CSV=0,1,2 bash scripts_best_v14/run_best_v14_raw_full_inference_eval.sh
```

Outputs are written under `experiments/official_eval_v14_raw_repro_*`.

## Evaluate Existing Predictions

```bash
bash scripts_best_v14/evaluate_prediction_dir.sh /path/to/merged_preds
```

## Original Scripts Kept For Traceability

- `launch_v14_weakclass_expert_20260605.sh`
- `run_v14_full_eval_and_hybrid_20260605.sh`
- `run_fair_v11_anchor_full_eval_parallel_20260604.sh`

The clean wrappers in `scripts_best_v14/` are the recommended entry points.
