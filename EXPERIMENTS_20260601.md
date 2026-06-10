# 2026-06-01 Progress Notes

## Current Best Full-Test Evidence

- Best existing full-test postprocess result:
  `experiments/postprocess_gatecap_sweep_20260525_1208/v5b/summary.tsv`
- Variant: `hull_k100_rel0p15_pad0_open_tight6`
- Metrics:
  - `macro_mAP = 0.12588637`
  - `macro_AP50 = 0.25781092`
  - `macro_AP75 = 0.10283521`
  - `micro_mAP = 0.19761532`
  - `macro_pearson_r = 0.61559710`

Baseline comparison from the same sweep:

- `baseline0420/hull_k100_rel0p15_pad0_loose_noclass8`
- `macro_mAP = 0.11039259`
- Absolute gain of v5b best: `+0.01549379`

## Postprocess Complementarity Check

Script added:

- `make_perclass_postprocess_oracle.py`

Run:

```bash
python3 make_perclass_postprocess_oracle.py \
  --roots experiments/postprocess_gatecap_sweep_20260525_1208/baseline0420 \
          experiments/postprocess_gatecap_sweep_20260525_1208/v5b \
          experiments/postprocess_gatecap_sweep_20260525_1208/v7h \
  --out-dir experiments/perclass_oracle_composite_20260601_1120
```

Result:

- `macro_mAP = 0.1265806552`
- `macro_AP50 = 0.2605370685`
- `macro_AP75 = 0.1028352108`
- `micro_mAP = 0.1979181745`
- `macro_pearson_r = 0.6521682587`

Interpretation:

- Per-class oracle over the existing sweep gives only a small gain over v5b
  (`+0.00069428` macro mAP).
- Existing baseline/v5b/v7h predictions are not strongly complementary.
- Large improvement is unlikely to come from simple per-class source selection
  alone.

## v9 Mild Fine-Tune

Launcher added:

- `launch_v9_v5b_energyheads_mild_20260601.sh`

Started in tmux:

- session: `avseld_v9_v5b_mild`
- launcher log:
  `experiments/formal_v9_v5b_energyheads_mild_acs20k_20260601_113636_launcher.log`
- training dir:
  `experiments/formal_v9_v5b_energyheads_mild_acs20k_20260601_113636_v9_v5b_energyheads_g0_b4`

Hypothesis:

- Use v5b best checkpoint as the stable detector/classifier base.
- Freeze detection/classification and train only energy heads.
- Keep all ACS train splits and augmentation.
- Use mild v5b-like energy losses, avoiding the heavy fullmap/dist losses that
  caused v8-style validation blow-up.

Key config:

- init: `formal_v5b_gtauxoff.../energy_seg_best.pth`
- train split: `^dev-train-(sony|tau)_acs[1-8]$`
- train/val frames per epoch: `20000 / 5000`
- batch size: `4`
- train scope: `energy_heads`
- trainable params after scope: `3.44M / 76.4M`
- disabled losses: detection, ROI cls, GT aux cls, distance, teacher23 pos,
  energy/fullmap distribution losses.

Initial observation:

- The first hundreds of steps are finite and moving downward.
- Early step examples moved from around `Tot=0.8-1.4` to many steps around
  `Tot=0.2-0.4`; full judgment needs epoch-level train/val summary.

## Author 2026-05-29 Evaluate Recheck

Author-side `evaluate.py` now uses IoU thresholds `[0.25, 0.50, 0.75]`.
Local `evaluate.py` was patched to that default and validated with:

- `python -m py_compile evaluate.py`
- 2-sequence serial vs parallel smoke check: all headline metrics matched
  exactly (`diff=0.0` for macro/micro mAP, AP50, AP75, Pearson).

Parallel full evaluation:

- script: `run_official_memlight_full_eval_20260601.sh`
- tmux: `avseld_official_parallel_eval_0601`
- output: `experiments/official_eval_author529_parallel_full_20260601/summary.tsv`
- workers: `EVAL_NUM_WORKERS=8`

Completed rows so far:

| model | macro_mAP | AP50 | AP75 | macro_pearson_r |
|---|---:|---:|---:|---:|
| baseline0420_hull_full | 0.02218280 | 0.02489342 | 0.00108553 | 0.51999677 |
| v5b_hull_full | 0.01985866 | 0.02163771 | 0.00130285 | 0.38336904 |

Important caveat:

- These are the older full-hull prediction directories, not the
  postprocess-sweep best directories.
- A second queued evaluation will recheck the real sweep-best predictions:
  `run_official_sweepbest_eval_20260601.sh`
- tmux queue: `avseld_sweepbest_eval_queue_0601`
- output: `experiments/official_eval_author529_sweepbest_full_20260601/summary.tsv`

Sweep-best variants queued:

| model | variant |
|---|---|
| baseline0420 | `hull_k100_rel0p15_pad0_loose_noclass8` |
| v5b | `hull_k100_rel0p15_pad0_open_tight6` |
| v7h | `hull_k100_rel0p20_pad1_open_tight6` |

## v9 Running Status

Current tmux:

- `avseld_v9_v5b_mild_nw0`
- training dir:
  `experiments/formal_v9_v5b_energyheads_mild_acs20k_20260601_1217_v9_v5b_energyheads_g7_b4_nw0`

Partial epoch-1 loss trend:

| window | total mean | total median | mask mean | energy mean | fullmap mean |
|---|---:|---:|---:|---:|---:|
| first 200 records | 0.4829 | 0.4510 | 0.3427 | 0.1208 | 0.0193 |
| latest 500 records | 0.2545 | 0.2445 | 0.1393 | 0.1012 | 0.0140 |

Interpretation:

- The mild energy-head-only run is learning the mask component in early
  epoch 1.
- Need epoch-level validation before deciding whether it avoids the previous
  overfitting pattern.
