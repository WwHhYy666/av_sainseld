# Model Architecture Report

This report reflects the packaged v14 system in this repository.

## Input Contract

- Training and inference use a 12-channel per-frame tensor with layout
  `[RGB(3), UpLAM acoustic bands(9)]`.
- RGB frames are read from `frames_dev`, resized to 360x180, and normalized to
  float values in `[0, 1]`.
- Audio is read from `eigen_dev`/`mic_dev` WAVs. `AcousticFeatureExtractor`
  loads the 2400-sample slice aligned to the 10 FPS video frame, builds
  visibility matrices, runs UpLAM, and projects the result to 9 equirectangular
  360x180 acoustic bands.

## Main Network

`EnergyInstanceModel` is an audiovisual instance-segmentation model:

- RGB stream: torchvision Mask R-CNN with ResNet-50-FPN backbone, used on the
  first 3 channels only.
- Acoustic stream: `AcousticFeaturePyramid`, a lightweight CNN pyramid that
  converts the 9 acoustic bands into FPN-aligned feature maps.
- FPN fusion: `CrossModalFPNFusion` applies CMAF-style cross-attention on
  compact pooled FPN tokens and adds a small gated acoustic residual to each
  visual FPN level.
- Optional visual context: `ResNetConformerFPNAdapter` adds gated Conformer
  residuals to visual FPN levels when `DCASE2026_USE_RESNET_CONFORMER=1`.
- ROI fusion: `RoICMAFFusionHead` can fuse pooled visual ROI features with
  pooled acoustic ROI features before classification.
- Task heads: RPN/box classifier for proposals/classes, `EnergyMaskHead` for
  per-instance 28x28 energy masks, `FPNEnergyDecoder` for full-frame energy
  maps, and `DistanceHead` for scalar source distance.

## Current Training Mode

The maintained v14 launcher is not pure audio. It uses RGB and acoustic
features jointly:

- `scripts_best_v14/train_best_v14_from_included_v12.sh` points to the ACS
  dataset's `frames_dev`, `labels_dev`, and `eigen_dev`.
- `launch_v11_lovasz_alldev_mapeval_20260602.sh`, inherited by v14, enables
  GPU acoustic extraction, GPU RGB preprocessing, hybrid detection fusion,
  ROI CMAF, and the ResNet-Conformer FPN adapter.
- No maintained `--audio_only`, `DCASE2026_AUDIO_ONLY`, or RGB-zeroing switch is
  implemented in the active training/inference path.

## Video Interface

The video branch already exists and is active. The expected video representation
is not a precomputed feature file; it is an extracted RGB frame directory under
`frames_dev`, synchronized at 10 FPS with the audio frame index. The model then
converts frames to features internally:

`frames_dev RGB frame -> RGB tensor -> Mask R-CNN ResNet-FPN -> optional
ResNet-Conformer -> FPN/ROI fusion with acoustic features`.

If a pure-audio variant is later required, the least disruptive strategy is to
add an explicit RGB-zeroing or learned-null-frame option at dataset/inference
loading time while preserving the 12-channel contract. If external video needs
to be added, generate the same `frames_dev/<split>/<seq>/<frame>.jpg|png`
layout at 10 FPS and 360x180 resolution instead of precomputing deep features.

## Augmentation

Offline ACS augmentation transforms labels and Eigenmike channels for eight ACS
cases and links matching frame directories. Online training augmentation applies
synchronized azimuth rolls and horizontal flips to the whole 12-channel tensor
and targets, RGB jitter to the first 3 channels, and acoustic band masking,
intensity scaling, and Gaussian noise to the 9 acoustic channels.
