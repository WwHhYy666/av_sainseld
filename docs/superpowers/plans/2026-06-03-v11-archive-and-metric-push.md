# v11 Archive and Metric Push Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Archive the current v11 checkpoint as a reproducible milestone, then prepare the first compliant two-track metric-push workflow.

**Architecture:** Keep preservation and experimentation separate. The release archive is a filesystem artifact under `releases/` and is not committed because it contains large checkpoints. The documentation, manifests, and experiment ledger are text artifacts that can be committed safely.

**Tech Stack:** Bash, Git, `sha256sum`, `tar` with optional `zstd`, existing DCASE2026 Task3 training/evaluation scripts, author-updated `evaluate.py`.

---

## File Structure

- Create directory: `releases/v11_lovasz_20260603_core_repro/`
  - Holds the unpacked reproducible v11 release.
- Create archive: `releases/v11_lovasz_20260603_core_repro.tar.zst` or `releases/v11_lovasz_20260603_core_repro.tar.gz`
  - Holds the compressed release package.
- Create: `releases/v11_lovasz_20260603_core_repro/README.md`
  - Human-facing summary of v11, metrics, data mode, resume command, and caveats.
- Create: `releases/v11_lovasz_20260603_core_repro/manifest.tsv`
  - Relative file path, byte size, and SHA256 checksum for each release file except `manifest.tsv` itself.
- Create: `releases/v11_lovasz_20260603_core_repro/git_info.txt`
  - Git commit, branch, remotes, and dirty-file summary.
- Create: `releases/v11_lovasz_20260603_core_repro/code.patch`
  - Current code patch for tracked modified files.
- Copy existing files into:
  - `releases/v11_lovasz_20260603_core_repro/scripts/`
  - `releases/v11_lovasz_20260603_core_repro/configs/`
  - `releases/v11_lovasz_20260603_core_repro/logs/`
  - `releases/v11_lovasz_20260603_core_repro/metrics/`
  - `releases/v11_lovasz_20260603_core_repro/checkpoints/`
- Create: `experiments/metric_push_20260603/README.md`
  - Explains the two-track experiment discipline.
- Create: `experiments/metric_push_20260603/candidate_runs.tsv`
  - Ledger for fair-dev and all-dev candidates.

No training source code is modified in this first implementation cycle.

## Constants

Use these paths exactly:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
V11_EXP=$ROOT/experiments/formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1
V11_EVAL=$ROOT/experiments/official_eval_v11_lovasz_best_full_20260603_parallel
RELEASE=$ROOT/releases/v11_lovasz_20260603_core_repro
METRIC_PUSH=$ROOT/experiments/metric_push_20260603
```

---

### Task 1: Verify v11 Inputs

**Files:**
- Read: `experiments/formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1/energy_seg_best.pth`
- Read: `experiments/formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1/epoch_checkpoints/`
- Read: `experiments/official_eval_v11_lovasz_best_full_20260603_parallel/summary.tsv`
- Read: `launch_v11_lovasz_alldev_mapeval_20260602.sh`

- [ ] **Step 1: Confirm required files exist**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
V11_EXP=$ROOT/experiments/formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1
V11_EVAL=$ROOT/experiments/official_eval_v11_lovasz_best_full_20260603_parallel
test -s "$V11_EXP/energy_seg_best.pth"
test -s "$V11_EXP/model_config.json"
test -s "$V11_EXP/train.log"
test -s "$V11_EXP/best_devtest_eval_summary.txt"
test -s "$V11_EVAL/summary.tsv"
test -s "$ROOT/launch_v11_lovasz_alldev_mapeval_20260602.sh"
find "$V11_EXP/epoch_checkpoints" -maxdepth 1 -type f -name 'energy_seg_epoch_*.pth' | sort
```

Expected:

```text
.../energy_seg_epoch_001.pth
.../energy_seg_epoch_002.pth
.../energy_seg_epoch_003.pth
.../energy_seg_epoch_004.pth
.../energy_seg_epoch_005.pth
```

- [ ] **Step 2: Confirm metric source**

Run:

```bash
cat "$V11_EVAL/summary.tsv"
```

Expected:

```text
model	macro_mAP	macro_AP50	macro_AP75	macro_pearson_r	micro_mAP	micro_AP50	micro_AP75	micro_pearson_r	metrics_json
v11_lovasz_best_full_parallel	0.13773621	0.16067176	0.00468562	0.60909625	0.18416964	0.21212527	0.00443674	0.62015454	...
```

---

### Task 2: Assemble the Core Release Directory

**Files:**
- Create: `releases/v11_lovasz_20260603_core_repro/`
- Copy from: v11 experiment and evaluation directories

- [ ] **Step 1: Create release subdirectories**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
RELEASE=$ROOT/releases/v11_lovasz_20260603_core_repro
mkdir -p \
  "$RELEASE/scripts" \
  "$RELEASE/configs" \
  "$RELEASE/logs" \
  "$RELEASE/metrics" \
  "$RELEASE/checkpoints/epoch_checkpoints"
```

Expected: command exits with status `0`.

- [ ] **Step 2: Copy scripts, configs, logs, metrics, and checkpoints**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
V11_EXP=$ROOT/experiments/formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1
V11_EVAL=$ROOT/experiments/official_eval_v11_lovasz_best_full_20260603_parallel
RELEASE=$ROOT/releases/v11_lovasz_20260603_core_repro

cp "$ROOT/launch_v11_lovasz_alldev_mapeval_20260602.sh" "$RELEASE/scripts/"
cp "$V11_EXP/model_config.json" "$RELEASE/configs/"
cp "$V11_EXP/train.log" "$RELEASE/logs/"
cp "$V11_EXP/best_devtest_eval_summary.txt" "$RELEASE/metrics/"
cp "$V11_EXP/best_devtest_metrics.json" "$RELEASE/metrics/"
cp "$V11_EVAL/summary.tsv" "$RELEASE/metrics/full_official_eval_summary.tsv"
cp "$V11_EVAL/eval/metrics.json" "$RELEASE/metrics/full_official_eval_metrics.json"
cp "$V11_EXP/energy_seg_best.pth" "$RELEASE/checkpoints/"
cp "$V11_EXP"/epoch_checkpoints/energy_seg_epoch_*.pth "$RELEASE/checkpoints/epoch_checkpoints/"
if [ -s "$V11_EXP/error.log" ]; then cp "$V11_EXP/error.log" "$RELEASE/logs/"; fi
if [ -s "$V11_EXP/training_loss.png" ]; then cp "$V11_EXP/training_loss.png" "$RELEASE/metrics/"; fi
```

Expected: command exits with status `0`.

- [ ] **Step 3: Verify release file count and large checkpoint presence**

Run:

```bash
find "$RELEASE" -type f | sort
ls -lh "$RELEASE/checkpoints/energy_seg_best.pth"
```

Expected: output includes `energy_seg_best.pth`, `model_config.json`, `train.log`, `full_official_eval_summary.tsv`, and five epoch checkpoints.

---

### Task 3: Write Reproducibility Metadata

**Files:**
- Create: `releases/v11_lovasz_20260603_core_repro/git_info.txt`
- Create: `releases/v11_lovasz_20260603_core_repro/code.patch`
- Create: `releases/v11_lovasz_20260603_core_repro/README.md`

- [ ] **Step 1: Write git metadata**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
RELEASE=$ROOT/releases/v11_lovasz_20260603_core_repro
{
  echo "date=$(date -Iseconds)"
  echo "repo=$ROOT"
  echo "branch=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)"
  echo "commit=$(git -C "$ROOT" rev-parse HEAD)"
  echo
  echo "[remotes]"
  git -C "$ROOT" remote -v
  echo
  echo "[status --short]"
  git -C "$ROOT" status --short
  echo
  echo "[last commits]"
  git -C "$ROOT" log --oneline -10
} > "$RELEASE/git_info.txt"
```

Expected: `git_info.txt` contains a branch, commit hash, remote URL, and dirty-file summary.

- [ ] **Step 2: Write current code patch**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
RELEASE=$ROOT/releases/v11_lovasz_20260603_core_repro
git -C "$ROOT" diff -- . ':!releases/' ':!experiments/' ':!docs/superpowers/plans/' > "$RELEASE/code.patch"
```

Expected: `code.patch` exists. It may be non-empty because the working tree contains v11-era code changes.

- [ ] **Step 3: Write release README**

Create `releases/v11_lovasz_20260603_core_repro/README.md` with this exact content:

```markdown
# v11 Lovasz Core Repro Release

Date: 2026-06-03

This directory preserves the current best v11 SAI-SELD checkpoint as a reproducible milestone.

## Model

- Experiment: `formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1`
- Best checkpoint: `checkpoints/energy_seg_best.pth`
- Epoch checkpoints: `checkpoints/epoch_checkpoints/`
- Config: `configs/model_config.json`
- Launch script: `scripts/launch_v11_lovasz_alldev_mapeval_20260602.sh`

## Data Mode

This is an all-dev final-submission style checkpoint.

The launcher sets `DCASE2026_TRAIN_ON_ALL_DEV=1`, so training used dev-train plus dev-test labels from `labels_dev`. This does not use final blind test labels. Dev-test metrics from this run are label-leaked and must not be reported as a fair dev-test generalization result.

## Official-Style Full Evaluation

Source: `metrics/full_official_eval_summary.tsv`

| model | macro mAP | macro AP50 | macro AP75 | macro Pearson r | micro mAP | micro AP50 | micro AP75 | micro Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v11_lovasz_best_full_parallel | 0.13773621 | 0.16067176 | 0.00468562 | 0.60909625 | 0.18416964 | 0.21212527 | 0.00443674 | 0.62015454 |

Evaluation should use the author-updated `evaluate.py`. The local run used the current official-style evaluator with polygon rendering, a 100x50 canvas, IoU thresholds `[0.25, 0.50, 0.75]`, and the 20 MB JSON limit.

## Reproduce or Resume

To resume from this model, use `checkpoints/energy_seg_best.pth` as `DCASE2026_INIT_CHECKPOINT` and keep the config in `configs/model_config.json` aligned with the current code patch.

The exact working-tree patch at archive time is saved in `code.patch`. Repository identity and dirty-file state are saved in `git_info.txt`.

## Contents

- `checkpoints/energy_seg_best.pth`: best v11 checkpoint
- `checkpoints/epoch_checkpoints/`: epoch checkpoints for audit/resume
- `configs/model_config.json`: model/loss/training configuration
- `logs/train.log`: training log
- `logs/error.log`: stderr log, if present
- `metrics/full_official_eval_summary.tsv`: full evaluation summary
- `metrics/full_official_eval_metrics.json`: full evaluation JSON metrics
- `metrics/best_devtest_eval_summary.txt`: checkpoint-selection summary
- `metrics/best_devtest_metrics.json`: checkpoint-selection metrics
- `metrics/training_loss.png`: training loss plot, if present
- `scripts/launch_v11_lovasz_alldev_mapeval_20260602.sh`: original launcher
- `manifest.tsv`: release checksums
- `code.patch`: tracked code changes at archive time
- `git_info.txt`: git metadata at archive time

## Caveats

- This release is a strong final-style checkpoint, not a clean fair-dev experiment.
- Do not compare its dev-test checkpoint-selection metrics directly against dev-train-only baselines.
- Do not use class-dropping or evaluator-edge diagnostics as claims of model capability.
```

Expected: README clearly states all-dev label-leak caveat and full metric values.

---

### Task 4: Generate Manifest and Compressed Archive

**Files:**
- Create: `releases/v11_lovasz_20260603_core_repro/manifest.tsv`
- Create: `releases/v11_lovasz_20260603_core_repro.tar.zst` or `.tar.gz`

- [ ] **Step 1: Generate checksummed manifest**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
RELEASE=$ROOT/releases/v11_lovasz_20260603_core_repro
(
  cd "$RELEASE"
  printf 'path\tbytes\tsha256\n' > manifest.tsv
  find . -type f ! -name manifest.tsv -printf '%P\n' | sort | while read -r rel; do
    bytes=$(stat -c '%s' "$rel")
    sha=$(sha256sum "$rel" | awk '{print $1}')
    printf '%s\t%s\t%s\n' "$rel" "$bytes" "$sha" >> manifest.tsv
  done
)
```

Expected: `manifest.tsv` contains one header row and entries for the checkpoint, config, logs, metrics, README, patch, and git metadata.

- [ ] **Step 2: Verify manifest checksums**

Run:

```bash
RELEASE=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/releases/v11_lovasz_20260603_core_repro
(
  cd "$RELEASE"
  tail -n +2 manifest.tsv | awk -F '\t' '{print $3 "  " $1}' | sha256sum -c -
)
```

Expected: every line ends with `OK`.

- [ ] **Step 3: Create compressed archive**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
if command -v zstd >/dev/null 2>&1; then
  tar --use-compress-program='zstd -T0 -19' -cf "$ROOT/releases/v11_lovasz_20260603_core_repro.tar.zst" -C "$ROOT/releases" v11_lovasz_20260603_core_repro
  ARCHIVE="$ROOT/releases/v11_lovasz_20260603_core_repro.tar.zst"
else
  tar -czf "$ROOT/releases/v11_lovasz_20260603_core_repro.tar.gz" -C "$ROOT/releases" v11_lovasz_20260603_core_repro
  ARCHIVE="$ROOT/releases/v11_lovasz_20260603_core_repro.tar.gz"
fi
echo "$ARCHIVE"
```

Expected: command prints the archive path and exits with status `0`.

- [ ] **Step 4: Verify archive listing**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
ARCHIVE=$(ls "$ROOT"/releases/v11_lovasz_20260603_core_repro.tar.* | head -1)
case "$ARCHIVE" in
  *.tar.zst) tar --use-compress-program=zstd -tf "$ARCHIVE" ;;
  *.tar.gz) tar -tzf "$ARCHIVE" ;;
esac | rg 'energy_seg_best.pth|full_official_eval_summary.tsv|README.md|manifest.tsv|code.patch'
```

Expected: output includes:

```text
v11_lovasz_20260603_core_repro/README.md
v11_lovasz_20260603_core_repro/code.patch
v11_lovasz_20260603_core_repro/manifest.tsv
v11_lovasz_20260603_core_repro/metrics/full_official_eval_summary.tsv
v11_lovasz_20260603_core_repro/checkpoints/energy_seg_best.pth
```

---

### Task 5: Create Two-Track Experiment Ledger

**Files:**
- Create: `experiments/metric_push_20260603/README.md`
- Create: `experiments/metric_push_20260603/candidate_runs.tsv`

- [ ] **Step 1: Create metric-push directory**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
METRIC_PUSH=$ROOT/experiments/metric_push_20260603
mkdir -p "$METRIC_PUSH"
```

Expected: command exits with status `0`.

- [ ] **Step 2: Write metric-push README**

Create `experiments/metric_push_20260603/README.md` with this exact content:

```markdown
# Metric Push 2026-06-03

This directory tracks post-v11 experiments.

## Tracks

- `fair-dev`: train on dev-train only and evaluate on dev-test. Use this to decide whether a method generalizes.
- `submission/all-dev`: train with all public development labels. Use this only for final-submission style candidates.

## Current Anchor

| candidate | track | macro mAP | macro AP50 | macro AP75 | micro mAP | note |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v11_lovasz_best_full_parallel | submission/all-dev | 0.13773621 | 0.16067176 | 0.00468562 | 0.18416964 | current clean all-dev anchor |

## Rules

- Use the author-updated `evaluate.py`.
- Record the evaluated sequence count and JSON size.
- Do not promote class-dropping or no-detection macro-skip diagnostics as real model improvements.
- Keep all-dev and fair-dev claims separate.
- Run full evaluation only for candidates that pass a smoke or fair-dev check.
```

Expected: README names both tracks and the v11 anchor.

- [ ] **Step 3: Write candidate ledger header and anchor row**

Run:

```bash
METRIC_PUSH=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/metric_push_20260603
cat > "$METRIC_PUSH/candidate_runs.tsv" <<'EOF'
date	track	candidate	status	init_checkpoint	train_data	eval_data	export_mode	score_calibration	macro_mAP	macro_AP50	macro_AP75	micro_mAP	micro_AP50	micro_AP75	macro_pearson_r	json_mb	num_sequences	notes	artifact
2026-06-03	submission/all-dev	v11_lovasz_best_full_parallel	done	energy_seg_best.pth	dev-train+dev-test labels	labels_dev full 78	dense energy hull	none	0.13773621	0.16067176	0.00468562	0.18416964	0.21212527	0.00443674	0.60909625	unknown	78	current clean all-dev anchor; not fair dev-test	../official_eval_v11_lovasz_best_full_20260603_parallel/summary.tsv
EOF
```

Expected: `candidate_runs.tsv` has a header and one v11 anchor row.

---

### Task 6: Record First Experiment Queue

**Files:**
- Create: `experiments/metric_push_20260603/next_experiments.md`

- [ ] **Step 1: Write first experiment queue**

Create `experiments/metric_push_20260603/next_experiments.md` with this exact content:

```markdown
# Next Experiments

The first post-v11 experiments should be small and compliance-safe.

## Queue

1. `fair_v11_export_anchor`
   - Track: fair-dev
   - Purpose: establish a clean dev-train to dev-test anchor using the same dense/hull export family.
   - Promotion rule: only use it to compare method changes, not to beat all-dev v11.

2. `fair_tail_score_sweep`
   - Track: fair-dev
   - Purpose: sweep per-class score temperature/bias for weak classes without dropping any class.
   - Weak classes of interest: `Musical instrument`, `Water tap`, `Bell`, `Knock`, `Telephone`, `Clapping`.
   - Promotion rule: promote only if macro mAP or weak-class AP improves without large drops in strong classes.

3. `all_dev_tail_score_sweep_best`
   - Track: submission/all-dev
   - Purpose: apply the best fair-dev score calibration to v11 all-dev predictions.
   - Promotion rule: full-set macro mAP must exceed `0.13773621` and keep all classes represented.

4. `fair_tail_sampling_smoke`
   - Track: fair-dev
   - Purpose: short training run from v11-compatible initialization with tail-aware sampling and conservative ROI/energy-head updates.
   - Promotion rule: sampled author-eval mAP should not drop and weak-class recall should improve.

5. `all_dev_tail_sampling_candidate`
   - Track: submission/all-dev
   - Purpose: run the fair-approved sampling change from v11 best on all public dev labels.
   - Promotion rule: full-set macro mAP must beat the v11 anchor and remain rule-compliant.
```

Expected: file lists five concrete experiments and promotion rules.

---

### Task 7: Final Verification and Commit Lightweight Artifacts

**Files:**
- Verify: `releases/v11_lovasz_20260603_core_repro/manifest.tsv`
- Verify: `releases/v11_lovasz_20260603_core_repro.tar.*`
- Commit only lightweight docs/ledger files

- [ ] **Step 1: Verify release directory and archive sizes**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
du -sh "$ROOT/releases/v11_lovasz_20260603_core_repro"
ls -lh "$ROOT"/releases/v11_lovasz_20260603_core_repro.tar.*
```

Expected: release directory and archive exist. Size is expected to be around checkpoint scale because epoch checkpoints are included.

- [ ] **Step 2: Verify text files**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
rg -n 'all-dev final-submission style|0.13773621|fair-dev|submission/all-dev|author-updated' \
  "$ROOT/releases/v11_lovasz_20260603_core_repro/README.md" \
  "$ROOT/experiments/metric_push_20260603/README.md" \
  "$ROOT/experiments/metric_push_20260603/next_experiments.md"
```

Expected: output shows the all-dev caveat, v11 metric, fair-dev track, submission/all-dev track, and author-updated evaluator.

- [ ] **Step 3: Check git status before commit**

Run:

```bash
git -C /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline status --short
```

Expected: output may include many pre-existing dirty files. Confirm that only these new lightweight files are intended for commit:

```text
?? experiments/metric_push_20260603/README.md
?? experiments/metric_push_20260603/candidate_runs.tsv
?? experiments/metric_push_20260603/next_experiments.md
```

Do not commit `releases/v11_lovasz_20260603_core_repro/` or the compressed archive because they contain large checkpoint files.

- [ ] **Step 4: Commit lightweight experiment ledger**

Run:

```bash
ROOT=/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline
git -C "$ROOT" add \
  experiments/metric_push_20260603/README.md \
  experiments/metric_push_20260603/candidate_runs.tsv \
  experiments/metric_push_20260603/next_experiments.md
git -C "$ROOT" -c user.name=Codex -c user.email=codex@local commit -m "docs: add post-v11 metric push ledger"
```

Expected: a commit is created for the lightweight ledger files only.

---

## Self-Review

Spec coverage:

- v11 core archive: Tasks 1-4.
- v11 README with all-dev caveat: Task 3.
- Archive compression and verification: Task 4.
- Two-track experiment structure: Tasks 5-6.
- Rule-compliant promotion criteria: Tasks 5-6.
- Avoid committing large checkpoints: Task 7.

Placeholder scan:

- No `TBD`, `TODO`, `fill in later`, or vague "handle edge cases" instructions are present.

Type and path consistency:

- `ROOT`, `V11_EXP`, `V11_EVAL`, `RELEASE`, and `METRIC_PUSH` are defined consistently.
- Metric values match the approved design document and v11 summary.

