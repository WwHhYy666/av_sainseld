# Literature-Guided Plan, 2026-06-01

This note records the current evidence and the next experiments for DCASE2026
Task 3 SAI-SELD.  The goal is metric improvement, so every item below is tied
to full-test evaluation with the author-updated evaluator whenever possible.

## Current Hard Evidence

- Author `evaluate.py` uses IoU thresholds `[0.25, 0.50, 0.75]` and a 20 MB
  JSON limit.  Local `evaluate.py` matches this default.
- The official task page still describes a Gaussian rendering pipeline in the
  prose, but the current baseline repository `evaluate.py` is the authoritative
  implementation we are optimizing against.  It renders polygons with
  `scipy.interpolate.griddata` on a `100x50` canvas, then computes soft IoU/AP
  at `[0.25, 0.50, 0.75]`.  Therefore sparse peak exports are structurally
  disadvantaged; hull/region exports are the correct post-processing family.
- Full author529 re-evaluation shows the old full-hull predictions are very
  low and baseline is slightly ahead:
  - baseline0420_hull_full: macro mAP `0.02218280`
  - v5b_hull_full: macro mAP `0.01985866`
  - v7h_hull_full: macro mAP `0.01997941`
  - v7m_hull_full: macro mAP `0.01998692`
- The previous high `~0.12` mAP postprocess number came from a small/sample
  or mismatched setting, not a reliable full-test result.
- Domain gap is real: train and test rooms are disjoint, and class priors shift
  strongly.  This explains why validation can look unstable even when losses
  decrease.
- The DCASE 2023 task page explicitly notes missing videos for
  `fold3_room21_mix001` to `fold3_room21_mix012`; our logs show those same
  frameless sequences being skipped.  The dataset is therefore not perfectly
  clean for audiovisual training.
- The all-dev v10 run initially died before training while building the
  annotation cache: `json.load()` raised `MemoryError` on large ACS label JSONs.
  `model.py` now uses streaming annotation parsing plus a temporary SQLite
  table and atomic cache replacement.  A real smoke test on
  `fold3_room13_mix009_std.json` (about 360 MB) successfully built a cache with
  `3886` frames and `10571` annotations, peak RSS about `700 MB`.

## Literature Signals That Transfer Here

- DCASE2026 Task3 official page: SAI-SELD is explicitly dense
  acoustic-image/mask prediction, not conventional sparse DOA SELD.  It also
  states that, at evaluation stage, participants can decide how much of the
  development dataset to use for training/validation.  This makes all-dev
  final-style training a valid upper-bound experiment, although it is not a fair
  dev-test comparison.
- The same official page lists external resources and pretrained models that
  are task-compatible or rule-compatible, including FSD50K, ESC-50, Kinetics,
  SoundQ, SELDVisualSynth, AudibleLight, CLAP, DINOv2, Depth Anything,
  GroundingDINO, YOLOv8, SurrRoom, and PSELDNets.  The most directly useful for
  this repo are AudibleLight/SELDVisualSynth/SoundQ for synthetic SAI-style data
  and CLAP/DINOv2/Depth Anything for semantic/depth priors.
- DCASE2023 AV baseline / Sony code: classic AV-SELD uses Multi-ACCDOA,
  object-detector-derived visual cues, and joint activity/location prediction.
  This supports keeping a strong 2023 teacher/prior as an optional auxiliary
  source, but the output format is not directly compatible with SAI mask mAP.
- Berghi et al. 2024, AV-SELD embeddings: ResNet50/I3D visual embeddings,
  AV-Conformer, and CMAF are effective without heavy post-processing.  We have
  already implemented the closest compatible pieces: ROI-CMAF and
  ResNet-Conformer.
- Berghi & Jackson 2024 DCASE2024 report: AV-Conformer plus pre-trained SELD
  audio encoder improves detection/localization, but rare classes can drop when
  the system gets more complex.  This matches our category collapse/overfit
  observations and argues against blindly adding more losses.
- DCASE2023 technical reports: ACS, ResNet-Conformer, external public datasets,
  video augmentation, model ensemble/post-processing, and KD are common
  improvement routes.  We already use ACS and ResNet-Conformer; the remaining
  feasible routes are mAP-aligned post-processing, all-dev final-style
  fine-tuning, external synthetic mixtures, and teacher priors.
- Multi-ACCDOA/ADPIT remains useful for overlapping same-class SELD, but for
  this SAI task the main mismatch is not track permutation; it is foreground
  detection/classification plus mask-region export under the new evaluator.
- MVANet (2024) and DCASE2024 AV-SDE work emphasize multi-stage visual
  attention and explicit distance-aware Cartesian output for audiovisual SELD.
  This supports keeping visual attention modules, but in our SAI setup the
  visual branch should be treated as a proposal/semantic prior, not as the
  only localization signal.
- SoundQ provides an open DCASE task3-format audiovisual SELD generation path.
  It is more directly useful than generic audio-only datasets if we decide to
  synthesize legal external training data, because it can preserve AV/SELD
  structure instead of only clip-level class labels.
- UpLAM/LAM acoustic mapping work supports using dense acoustic-image targets,
  but the current evaluator rewards region overlap after polygon rendering.
  Therefore training losses should stay close to soft-IoU/Dice/Tversky style
  region objectives and should not overweight pointwise MSE/dist losses.
- Segmentation literature suggests focal/Tversky/Generalized-Dice/Boundary or
  Lovasz-style losses for long-tailed small foreground regions.  In this repo
  we already have focal/Tversky hooks; the safe version is to enable them with
  low weights and freeze fragile ROI classification, rather than stacking large
  losses on all branches.

## Code Fix Applied

`train.py` now passes these dev-test inference parameters through to
`run_inference_for_sequences`:

- `DCASE2026_DEVTEST_ENERGY_SOURCE`
- `DCASE2026_DEVTEST_ENERGY_EXPORT_MODE`
- `DCASE2026_DEVTEST_ENERGY_REGION_REL_THR`
- `DCASE2026_DEVTEST_ENERGY_REGION_PAD`

This is important because checkpoint selection by dev-test mAP can now use the
same hull/region export as formal inference, instead of silently falling back to
old sparse top-k export.

## Running Experiment: v10

Launcher:

- `launch_v10_alldev_roi_energy_mapeval_20260601.sh`

Experiment:

- original failed before training:
  `formal_v10_alldev_roi_energy_mapeval_20260601_201540_v10_alldev_roi_energy_g2_b1`
- restarted after streaming-cache fix:
  `formal_v10_alldev_roi_energy_mapeval_20260601_2040_v10_alldev_roi_streamcache_g0_b1`

Purpose:

- Final-submission-style upper-bound run.
- Uses dev-train + dev-test labels via `DCASE2026_TRAIN_ON_ALL_DEV=1`.
- This is label-leaked for dev-test and must not be used as a fair validation
  comparison.  It is useful to test whether the distribution gap is the main
  barrier and to produce a final-style checkpoint if allowed.

Key settings:

- Init: v5b best checkpoint.
- Architecture: v5b-compatible hybrid fusion + ROI-CMAF + ResNet-Conformer.
- Train scope: `roi_energy_heads`.
- Frozen: RPN and large RGB backbone/FPN.
- Trainable: ROI box head, ROI classifier/regressor, ROI-CMAF,
  ResNet-Conformer, energy head/decoder.
- Losses: mild detection/classification plus mild energy mask/IoU/fullmap.
- Dev-test checkpoint selection: every 2 epochs on 8 sequences, using hull
  export (`energy_top_k=100`, `rel_thr=0.20`, `pad=1`).

Expected readout:

- If v10 improves sampled mAP but full-test remains low, post-processing and
  score calibration are still the bottleneck.
- If v10 improves full-test materially, the train/test distribution gap is a
  major bottleneck and all-dev/final-style training is the strongest route.
- If v10 overfits immediately, the ROI classification/objectness branch is too
  fragile and should be replaced or distilled from the 2023 teacher rather than
  further fine-tuned.

Current status:

- The restarted v10 has finished both all-dev SQLite cache builds and has
  entered training.
- It loaded the v5b `energy_seg_best.pth` checkpoint with `missing=0` and
  `unexpected=0`.
- Epoch 1 is in the `heads+FPN only` phase with about `32.6M / 76.4M`
  parameters active.
- Early loss statistics from the log show that the dense mask/energy branches
  are learning, while the ROI classification branch is nearly flat:
  - first 500 logged train steps: `Tot=0.3805`, `mask=0.1493`,
    `energy=0.0994`, `cls=0.0968`
  - latest 500 logged train steps at the time of inspection:
    `Tot=0.2949`, `mask=0.0690`, `energy=0.0810`, `cls=0.0975`
- This supports the current diagnosis: localization/energy supervision can
  move, but class/objectness calibration remains the fragile part under the
  long-tail and room/domain shift.

## Next Priority After v10 Starts Training

1. Monitor cache build, checkpoint loading, and first epoch losses.
2. At epoch 2, inspect sampled hull mAP and per-class failure modes.
3. If sampled mAP is promising, run full author529 evaluation on the best v10
   checkpoint with the same hull export.
4. If sampled mAP is not promising, freeze ROI classification and train only
   energy heads; separately test 2023 class/count priors as inference-time
   replacements.
5. If all-dev helps but still saturates low, generate a small legal synthetic
   set with AudibleLight/SELDVisualSynth-style labels and train only
   classification/proposal calibration first.
6. Only after these checks, spend time on larger external public data synthesis.

## Updated Dataset Diagnosis, 2026-06-01

New diagnostic artifacts:

- `diagnose_stairs26_dataset.py`
- `DATASET_DIAGNOSIS_20260601.txt`
- `DATASET_CLASS_SHIFT_20260601.tsv`
- `DATASET_DIAGNOSIS_SUMMARY_20260601.md`

Key evidence:

- Dev-train and dev-test rooms are fully disjoint:
  train rooms `4,6,7,9,12,13,14,21,22`; dev-test rooms
  `2,8,10,15,16,23,24`.
- Sony ACS training labels include 96 labeled but frameless sequences:
  `fold3_room21_mix001` to `fold3_room21_mix012` repeated across
  `dev-train-sony_acs1` ... `dev-train-sony_acs8`.
- Class prior shift is severe.  In dev-test, relative to train:
  `Musical instrument` is `6.82x`, `Water tap` is `4.51x`, and `Bell` is
  `8.06x`, while `Female speech` and `Domestic sounds` are about `0.65x`.
- This makes ROI classifier overfit/category collapse a data-driven failure,
  not just an implementation accident.

Immediate consequence:

- Do not rely on train loss alone.
- For fair experiments, use full author-updated evaluation and per-class
  breakdowns.
- For final-style runs, all-dev training is a useful upper-bound because the
  official development rooms/class priors are not exchangeable.

## Source Links

- DCASE2026 Task3 official page:
  https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes
- Sony AV-SELD DCASE2023 baseline:
  https://github.com/sony/audio-visual-seld-dcase2023
- DCASE2024 SE ResNet-Conformer report:
  https://arxiv.org/abs/2407.09021
- DCASE2024 AV-Conformer/depth-cue report:
  https://arxiv.org/abs/2410.22271
- DCASE2024 synthetic SELD mixtures:
  https://zenodo.org/records/10932241
- Fusion of Audio and Visual Embeddings for SELD:
  https://arxiv.org/abs/2312.09034
- MVANet:
  https://arxiv.org/abs/2411.14153
- SoundQ:
  https://github.com/aromanusc/SoundQ
- UpLAM/LAM acoustic mapping:
  https://qmro.qmul.ac.uk/xmlui/bitstream/handle/123456789/109977/Roman%20Latent%20Acoustic%20Mapping%202025%20Accepted.pdf
