# Dataset Notes

This package keeps only lightweight dataset metadata and symlinks. The actual
STARSS23/STAIRS26 media is not copied into the repository.

## Local Links

`data_dcase2023_task3/list_dataset/` was copied from
`/home/yishuoyang/AV-SELD/data_dcase2023_task3/list_dataset/`.

The remaining entries under `data_dcase2023_task3/` are symlinks to local
STARSS23 data:

```text
foa_dev      -> /home/dcase_task3/data/why/STARSS23/foa_dev
mic_dev      -> /home/dcase_task3/data/why/STARSS23/mic_dev
metadata_dev -> /home/dcase_task3/data/why/STARSS23/metadata_dev
frames_dev   -> /home/dcase_task3/data/why/STARSS23/frames_dev
video_dev    -> /home/dcase_task3/data/why/STARSS23/video_dev
foa_eval     -> /home/dcase_task3/data/why/STARSS23/foa_eval
mic_eval     -> /home/dcase_task3/data/why/STARSS23/mic_eval
video_eval   -> /home/dcase_task3/data/why/STARSS23/video_eval
```

`data_links/STAIRS26/` points to the local STAIRS26 labels and Eigenmike audio:

```text
labels_dev -> /home/dcase_task3/data/why/STAIRS26/labels_dev/labels_dev
eigen_dev  -> /home/dcase_task3/data/why/STAIRS26/32ch_audio_dev/eigen_dev
frames_dev -> /home/dcase_task3/data/why/STARSS23/frames_dev
```

## Consistency Check

The original STARSS23 list files and local STARSS23 list files match after
normalizing the local `./data_dcase2023_task3/` prefix. The original tiny list
files were not present locally, so they were copied from the original project.

For STAIRS26 labels:

- dev-test labels: 78 common files, 0 byte mismatches between the original ACS
  dataset and `/home/dcase_task3/data/why/STAIRS26/labels_dev/labels_dev`.
- train labels used by the best v14 training are ACS-transformed splits
  `dev-train-{sony,tau}_acs1..8`. These are additional augmented labels and are
  not the same as the plain local `dev-train-{sony,tau}` labels.

For reproducible v14 training, `/home/dcase_task3/data/why/STAIRS26_ACS_20260426`
is expected. On this machine it is currently a symlink to the original generated
ACS dataset under `/home/yishuoyang/dataset/decase_challenge/`.

To generate the ACS dataset from local STARSS23/STAIRS26 links instead:

```bash
cd /home/dcase_task3/code/why_challenge/dcase2026/task3/track2/av_sai_seld
bash scripts_best_v14/prepare_local_acs_dataset.sh
```

The generated ACS dataset is large: the existing reference copy is about 194G.

Frame coverage audit:

- Source ACS audio/labels contain 798 sequence entries.
- Source ACS frames contain 702 sequence entries.
- The 96 missing frame entries are
  `dev-train-sony_acs{1..8}/fold3_room21_mix001..012`.
- The corresponding original MP4 files are absent in both the source project
  and `/home/dcase_task3/data/why/STARSS23`, so exact video-frame generation is
  not possible for those items.
- The loader skips frameless sequences by default, so the source training path
  effectively uses 624 ACS train sequences with frames plus 78 dev-test
  sequences with frames.

See `ACS_FRAME_COVERAGE_AUDIT.md` and
`scripts_best_v14/audit_acs_frame_coverage.sh`.

## Data Augmentation Used By v14

Offline augmentation:

- `prepare_stairs26_acs.py` creates eight ACS cases for train splits. It
  transforms azimuth/elevation labels, remaps Eigenmike channels, and links the
  corresponding STARSS23 frame directories.

Online training augmentation:

- Azimuth rotation.
- Horizontal flip with probability 0.5.
- RGB jitter with probability 0.8.
- Acoustic band masking with up to 4 bands.
- Acoustic intensity scaling in the range 0.6 to 1.4.
- Acoustic Gaussian noise with std 0.03.
- GT box jitter; v14 uses `DCASE2026_GT_BOX_JITTER_FRAC=0.015`.
- v14 weak-class focused sampling with classes `10,11` and sample fraction
  `0.55`.
