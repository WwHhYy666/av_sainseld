# v11 Archive and Metric Push Design

Date: 2026-06-03

## Goal

Preserve the current `v11_lovasz` system as a reproducible milestone, then
continue improving DCASE2026 Task 3 SAI-SELD metrics with a two-track workflow:

- `submission/all-dev`: final-submission style training that may use all public
  development labels when allowed by the challenge rules.
- `fair-dev`: clean dev-train to dev-test validation for deciding whether a
  change is genuinely useful before spending full evaluation time.

The primary optimization target is full-set macro mAP under the author-updated
`evaluate.py`, not training loss alone.

## Current Evidence Snapshot

The current strongest clean submission-route checkpoint is:

- Experiment:
  `experiments/formal_v11_lovasz_alldev_mapeval_20260602_1838_v11_lovasz_g5_b1`
- Best checkpoint: `energy_seg_best.pth`
- Training scope: `roi_energy_heads`
- Target mode: `dense_eval`
- Export/evaluation family: dense energy region/hull, not sparse top peaks
- Training data mode: `DCASE2026_TRAIN_ON_ALL_DEV=1`
- Training split meaning: dev-train plus dev-test labels from `labels_dev`, not
  final blind test data

Full official-style evaluation snapshot:

| model | macro mAP | macro AP50 | macro AP75 | micro mAP |
| --- | ---: | ---: | ---: | ---: |
| baseline0420_hull_full | 0.02218280 | 0.02489342 | 0.00108553 | 0.02682468 |
| v10_epoch4 | 0.12147358 | 0.13974103 | 0.00694030 | 0.17370747 |
| v11_lovasz_best_full_parallel | 0.13773621 | 0.16067176 | 0.00468562 | 0.18416964 |

Post-hoc calibration diagnostics showed that simple clean filters did not
improve v11:

| variant | macro mAP | note |
| --- | ---: | --- |
| score >= 0.30 | 0.13472573 | dropped below v11 |
| top1 per frame/class | 0.13501109 | dropped below v11 |
| drop weak classes | 0.18637204 | risky diagnostic; exploits macro skipping no-detection classes |

Therefore the next work should not depend on class-dropping tricks. It should
improve weak class recall and dense region quality while keeping all classes
present.

## Compliance Boundaries

The work must stay inside these constraints:

- Use the author-updated `evaluate.py` as the local evaluation source of truth.
  The current evaluator uses a 20 MB JSON limit, a `100x50` canvas, polygon
  interpolation, and IoU thresholds `[0.25, 0.50, 0.75]`.
- Do not use final blind evaluation data, human labels for blind test data, or
  any hidden/private data.
- Public external data, public pretrained models, and data augmentation are
  allowed only when their use is documented for the final system.
- All-dev training is acceptable only as a final-submission style route. Its
  dev-test numbers are label-leaked and must not be reported as fair validation.
- Fair-dev experiments must keep dev-test labels out of training.
- Any risky evaluator-edge diagnostic, such as dropping weak classes to exploit
  macro AP behavior, must be labeled as diagnostic and not presented as model
  capability.

## v11 Archive Design

Create a core reproducible archive under:

`releases/v11_lovasz_20260603_core_repro/`

The release directory should contain:

- `README.md`: concise human summary of the model, data mode, metrics,
  limitations, and how to resume/evaluate.
- `manifest.tsv`: file list with size and checksum.
- `code.patch`: current uncommitted code patch needed to reproduce v11.
- `git_info.txt`: current commit hash, branch, remote, and dirty-file summary.
- `scripts/launch_v11_lovasz_alldev_mapeval_20260602.sh`: launch script copy.
- `configs/model_config.json`: v11 model config copy.
- `logs/train.log`: v11 train log copy.
- `logs/error.log`: v11 error log copy if present.
- `metrics/summary.tsv`: full official-style evaluation summary copy.
- `metrics/best_devtest_eval_summary.txt`: checkpoint-selection summary copy.
- `checkpoints/energy_seg_best.pth`: best checkpoint copy.
- `checkpoints/epoch_checkpoints/`: epoch checkpoint copies for resume/audit.

After assembling the directory, create a single compressed archive file:

`releases/v11_lovasz_20260603_core_repro.tar.zst`

If `zstd` is unavailable, use `tar.gz`. The archive step must verify that the
checkpoint and summary files can be listed from the archive.

## Two-Track Improvement Design

### Track A: submission/all-dev

Purpose: produce the strongest final-submission candidate.

Starting point:

- Initialize from `v11_lovasz` best checkpoint.
- Keep `DCASE2026_TRAIN_ON_ALL_DEV=1`.
- Use all public development labels, but never final blind labels.

Priority changes:

1. Weak class recall calibration:
   - Per-class score temperature/bias and export caps.
   - Keep all classes represented; no class-dropping leaderboard shortcut.
   - Validate JSON size under 20 MB.
2. Weak class fine-tuning:
   - Class-balanced or tail-aware sampling.
   - Lower LR for already-stable parts; higher LR only for ROI classifier and
     energy heads.
   - Early stopping based on mAP-style sampled evaluation, not only train loss.
3. Region quality:
   - Continue Lovasz/Dice/Tversky-style dense region objectives with modest
     weights.
   - Avoid reintroducing large distance or classification losses that previously
     destabilized training.
4. Teacher prior:
   - Use the 2023 AV-SELD model only as a legal public/pretrained auxiliary
     prior or distillation target.
   - Do not use GT/oracle proposals at inference.

Full evaluation should be reserved for experiments that pass a quick sampled
evaluation or show clear per-class recall improvement.

### Track B: fair-dev

Purpose: separate real generalization improvements from all-dev label leakage.

Settings:

- Train on dev-train only.
- Evaluate on dev-test only.
- Use the same author-updated evaluator and same export settings as Track A.

Priority experiments:

1. A fair v11-compatible baseline with the current best export path.
2. Tail-aware sampling and class-balanced loss.
3. Conservative ROI classifier fine-tuning or freezing variants.
4. Legal teacher-prior distillation without oracle data.
5. Data augmentation ablations.

A change should be promoted to Track A only when it improves fair-dev mAP or
solves a clear per-class failure without breaking JSON size or all-class output.

## External Data and Augmentation Strategy

External data is useful only if labels match this task closely enough.

Preferred order:

1. Officially recommended SAI/AV-SELD compatible synthetic resources, such as
   AudibleLight/SELDVisualSynth/SoundQ-style data, if labels can be converted to
   the required 13-class SAI JSON format.
2. Public pretrained models for semantic/audio priors, such as CLAP/DINOv2 or
   the 2023 AV-SELD checkpoint, used as auxiliary priors rather than replacing
   task labels.
3. Generic audio classification datasets only for weak class semantic
   calibration, not for mask/location training unless spatial labels can be
   generated legally and reliably.

Safe augmentations to test first:

- Audio gain/noise/reverb perturbation.
- Time shift and mild time stretch.
- Video frame color/blur/crop perturbation that preserves geometry.
- Tail-class oversampling.
- Synthetic respatialization only when output labels are generated by a
  documented, reproducible process.

## Evaluation and Promotion Rules

Every candidate should record:

- Training data mode: `fair-dev` or `all-dev`.
- Init checkpoint.
- Changed code/config.
- Export settings.
- Number of evaluated sequences.
- Macro mAP, AP50, AP75, micro mAP, Pearson r.
- Per-class AP/recall if available.
- JSON total size and per-file oversize count.
- Whether any evaluator-edge shortcut was used.

Promotion thresholds:

- Quick smoke: no schema errors, no oversize JSON, nonzero predictions for all
  expected classes, and sampled macro mAP not worse than the source checkpoint.
- Fair-dev promotion: improves fair-dev macro mAP or a weak class AP without a
  large drop in stronger classes.
- All-dev promotion: improves full-set macro mAP over `0.13773621` under the
  author-updated evaluator.
- Final candidate: full-set evaluation passes, archive/repro notes are updated,
  and the method remains rule-compliant.

## Risks and Mitigations

Risk: all-dev checkpoint selection overfits to dev-test labels.

Mitigation: label it as final-submission style only and use fair-dev track for
method decisions.

Risk: weak-class tuning increases false positives and hurts macro AP.

Mitigation: sweep per-class score calibration on fair-dev first, then run only
the best few all-dev variants.

Risk: more losses recreate the previous "loss stack" problem.

Mitigation: add one loss or sampling change at a time. Prefer low-weight
Lovasz/Tversky/Dice region losses over large classification or distance losses.

Risk: external data labels do not match SAI-SELD.

Mitigation: require a conversion audit before training. If labels are only
clip-level, use the data for semantic priors only.

Risk: archive becomes too large.

Mitigation: keep the core archive to checkpoint/config/log/metrics/patch and
avoid copying large inference JSON directories.

## Acceptance Criteria

This design is complete when:

1. v11 is archived as a single reproducible file plus an unpacked release
   directory.
2. The v11 README states clearly that it is an all-dev final-style checkpoint,
   not a fair dev-test result.
3. The next experiments are run in the two-track structure, with no mixing of
   fair-dev and all-dev claims.
4. Candidate improvements are promoted based on author-updated evaluation, not
   training loss alone.
5. Any external data/pretrained model use is documented and rule-compliant.
