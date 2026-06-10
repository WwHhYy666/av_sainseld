# STAIRS26 / DCASE2026 Dataset Diagnosis, 2026-06-01

This is a short, evidence-based answer to the question: "is the dataset itself
part of the problem?"  The answer is yes.  It is not proof that labels are
globally wrong, but it shows several hard distribution and data-integrity
issues that can plausibly dominate full-set mAP.

## Evidence

1. Dev-train and dev-test rooms are disjoint.
   - Train rooms from the 624-sequence cache:
     `4, 6, 7, 9, 12, 13, 14, 21, 22`
   - Dev-test rooms from the 78-sequence cache:
     `2, 8, 10, 15, 16, 23, 24`
   - This makes room/acoustic generalization a first-order problem.  A falling
     train loss does not imply full-test mAP should rise.

2. There are missing visual sequences in the Sony ACS training splits.
   - The label scan finds 96 labeled sequences with no frame/video directory:
     `fold3_room21_mix001` to `fold3_room21_mix012`, repeated across
     `dev-train-sony_acs1` ... `dev-train-sony_acs8`.
   - The training code therefore skips these sequences by default.

3. The data is extremely long-tailed.
   - In the train cache, `Female speech`, `Male speech`, `Domestic sounds`, and
     `Music` cover about 90.5% of frame-class pairs.
   - The rarest classes are tiny:
     `Knock=456` (`0.0340%`), `Bell=1112` (`0.0829%`),
     `Water tap=6744` (`0.5025%`), `Door open/close=6872` (`0.5120%`).
   - This explains the repeated category collapse into speech/music-like
     classes when the ROI classifier is trained aggressively.

4. Dev-test class priors shift strongly from train.
   - `Musical instrument`: `2.4231% -> 16.5183%` (`6.82x`)
   - `Water tap`: `0.5025% -> 2.2680%` (`4.51x`)
   - `Bell`: `0.0829% -> 0.6677%` (`8.06x`)
   - `Female speech`: `27.2359% -> 17.6168%` (`0.65x`)
   - `Domestic sounds`: `16.4312% -> 10.5161%` (`0.64x`)

5. The current official evaluator is not the same as the older webpage prose.
   - Local `evaluate.py` uses `100x50` canvas rendering with
     `scipy.interpolate.griddata`, a `20 MB` JSON cap, and IoU thresholds
     `[0.25, 0.50, 0.75]`.
   - Sparse top-peak export is structurally weak under this renderer; region or
     convex-hull export is the correct post-processing family.

## Metric Implications

The most likely full-set mAP bottleneck is a combination of:

- room/domain shift,
- long-tailed class prior shift,
- ROI class/objectness calibration,
- and evaluator-matched region export.

Because dev-test rooms and class priors differ this much, simply making the
model fit training masks better can easily overfit and lower the official
metric.  The highest-yield work should therefore prioritize:

1. final-style all-dev fine-tuning as an upper-bound/final-submission route,
2. class/score calibration and class-aware gates,
3. region/hull export tuned under the official GitHub evaluator,
4. freezing fragile ROI classification when training energy/localization heads,
5. external legal synthetic data only if it improves class/room coverage.

Full raw diagnostic output:

- `DATASET_DIAGNOSIS_20260601.txt`
- `DATASET_CLASS_SHIFT_20260601.tsv`
