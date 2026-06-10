# ACS Frame Coverage Audit

Audit date: 2026-06-10.

Source ACS root:

```text
/home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426
```

The source ACS preparation script transforms STAIRS26 labels and 32-channel
Eigenmike WAV files, then links frame directories from:

```text
/home/yishuoyang/dataset/decase_challenge/data_dcase2023_task3/frames_dev
```

The frame directories are extracted image folders. They are named like
`fold3_room4_mix001.mp4/00000.jpg`; they are not MP4 files.

## Result

Current source ACS counts, including symlinks:

```text
audio_count     798
label_count     798
frame_dir_count 702
```

There are 96 audio/label sequences without corresponding frame directories.
All of them are the same 12 source sequences repeated across ACS cases 1-8:

```text
dev-train-sony_acs{1..8}/fold3_room21_mix001
dev-train-sony_acs{1..8}/fold3_room21_mix002
dev-train-sony_acs{1..8}/fold3_room21_mix003
dev-train-sony_acs{1..8}/fold3_room21_mix004
dev-train-sony_acs{1..8}/fold3_room21_mix005
dev-train-sony_acs{1..8}/fold3_room21_mix006
dev-train-sony_acs{1..8}/fold3_room21_mix007
dev-train-sony_acs{1..8}/fold3_room21_mix008
dev-train-sony_acs{1..8}/fold3_room21_mix009
dev-train-sony_acs{1..8}/fold3_room21_mix010
dev-train-sony_acs{1..8}/fold3_room21_mix011
dev-train-sony_acs{1..8}/fold3_room21_mix012
```

The source project and local `/home/dcase_task3/data/why/STARSS23` both lack
the original MP4 and case-3 frame directories for these 12 sequences. STARSS23
has room21 videos starting at `fold3_room21_mix013.mp4`, but not mix001-mix012.

Because the original video is missing, generating real ACS-matched visual frames
for these 96 audio files is not possible. Using frames from another mix or
synthetic blank frames would make the visual stream no longer match the audio.

## Actual Loader Behavior

`model.py:get_sequence_infos()` skips sequences that do not have a frame
directory unless `DCASE2026_ALLOW_FRAMELESS=1` is set. Therefore the current
source training pipeline does not actually use those 96 frameless ACS audio
items; it trains on the 624 ACS train sequences that have frames and evaluates
on the 78 dev-test sequences that have frames.

## Re-run

```bash
cd /home/dcase_task3/code/why_challenge/dcase2026/task3/track2/av_sai_seld
bash scripts_best_v14/audit_acs_frame_coverage.sh /home/yishuoyang/dataset/decase_challenge/STAIRS26_ACS_20260426
```

If the missing original MP4 files are later recovered, extract or transform them
into the standard loader-visible layout:

```text
frames_dev/<split>/<seq>/<seq>_0000.png
```

or the source ACS layout:

```text
frames_dev/<base-split>/<acs-case>/<seq>.mp4/00000.jpg
```
