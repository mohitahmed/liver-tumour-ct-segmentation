# Liver and liver-tumour segmentation in CT, evaluated lesion by lesion

A small, reproducible U-Net project on the public LiTS data. The network is deliberately plain. The
point is the evaluation: a single mean Dice hides whether individual lesions are found, how wrong
the total tumour burden is, and how performance changes with lesion size. This project measures all three.

**Main findings** (16 held-out scans, 92 lesions)

- **Small lesions are often missed.** The main model finds 46 of 50 lesions of 1 ml or more, but only
  16 of 42 below 1 ml. Over six training runs, the count below 1 ml ranged from 16 to 27. A mean tumour Dice of 0.62
  does not show this.
- **Resampling is not the main cause.** Passing the *ground truth* through the same preprocessing
  still leaves 40 of the 42 small lesions detectable.
- **Extra slices did not improve Dice.** Five-slice (2.5D) input looked better on validation (tumour
  Dice 0.60 against 0.55), but not on test (0.62 for both). Training each model three times gave the same answer.
- **Averaging three training runs helped a little.** Tumour Dice rose from 0.62 to 0.65 on test. This was a later,
  secondary analysis.
- **Burden is usually close but occasionally far off.** The median error is 3.5 ml, the mean 17.9 ml.

![Dice against lesion volume](figures/dice_vs_lesion_volume.png)

## Results on the test set

This table shows the first training run of each model (seed 0). The 2.5D model was chosen on validation, before the
test set was used, so it is the headline result
even though the 2D model did as well on test. Brackets are 95% bootstrap intervals over scans.

| | **2.5D (chosen)** | 2D baseline | Ceiling* |
|---|---|---|---|
| Liver Dice, mean ± SD | **0.965 ± 0.010** | 0.964 ± 0.009 | 0.992 |
| Tumour Dice, mean ± SD | **0.616 ± 0.299** [0.46, 0.75] | 0.621 ± 0.285 [0.47, 0.76] | 0.924 |
| Tumour Dice, median | **0.705** | 0.716 | 0.945 |
| Lesions detected | **62 of 92 (67% [59, 81])** | 68 of 92 (74% [66, 89]) | 90 of 92 |
| False-positive lesions per scan | **1.3** [0.5, 2.4] | 2.1 [1.1, 3.2] | 0 |
| Burden error, mean / median | **17.9 / 3.5 ml** | 15.0 / 1.8 ml | 0.6 / 0.3 ml |
| Burden bias [95% limits of agreement] | **-8.6 ml** [-67.9, 50.6] | -10.4 ml [-68.9, 48.1] | -0.5 ml |

\* Ground truth resampled to the working grid and back: the best score this preprocessing allows.

| Lesion volume | Lesions | Detected, 2.5D | Detected, 2D | Mean lesion Dice, 2.5D | Ceiling Dice |
|---|---|---|---|---|---|
| < 1 ml | 42 | 16 (38%) | 21 (50%) | 0.24 | 0.72 |
| 1-10 ml | 30 | 27 (90%) | 27 (90%) | 0.55 | 0.91 |
| > 10 ml | 20 | 19 (95%) | 20 (100%) | 0.78 | 0.96 |

Missed lesions count as Dice 0.

**2D against 2.5D.** The paired difference in tumour Dice is -0.006 [-0.038, 0.032], so there is no
evidence that the extra slices helped. The 2.5D model detects fewer lesions and raises fewer false
alarms, but that comes from its stricter size filter (0.2 ml against 0.1 ml, both set on validation): with 0.1 ml for
both, it finds 71 lesions against 68, with 1.8 false alarms per scan against 2.1.

**Scans without tumour.** Dice is undefined for these, so they are excluded from tumour Dice and
reported separately. The test set has two; the 2.5D model marked a false 0.2 ml lesion in one of them.

![Predicted and true tumour burden](figures/tumour_burden.png)

The mean true burden is 99.8 ml. In the worst relative failure, a 20 ml burden was predicted as 61 ml.
The largest burdens tend to be underestimated.

![Best and worst cases](figures/best_worst_cases.png)

Best and worst test scans by tumour Dice. In the worst, a single 0.7 ml low-contrast lesion is missed and
a different spot is marked.

![Training curves](figures/training_curves.png)

Dots mark the checkpoints used. Validation tumour Dice moves by about 0.05 between checks. That is
as large as the gap between the models, which is why the validation advantage was not trusted.

## Does the result hold across seeds?

Both models were trained twice more, changing only the random seed. **These runs were planned after the first test
results were known**, under rules [written down before training](docs/design.md#extra-seeds). The headline stays the
seed 0 model chosen on validation, whatever the new runs show.

| Test set, seeds 0 / 1 / 2 | 2D | 2.5D | 2.5D minus 2D | Same direction? |
|---|---|---|---|---|
| Tumour Dice, mean | 0.621 / 0.610 / 0.623 | 0.616 / 0.621 / 0.638 | -0.006 / +0.010 / +0.015 | No |
| Lesions detected, of 92 | 68 / 71 / 75 | 62 / 68 / 67 | -6 / -3 / -8 | Yes |
| - under 1 ml, of 42 | 21 / 24 / 27 | 16 / 21 / 20 | -5 / -3 / -7 | Yes |
| - 1 to 10 ml, of 30 | 27 / 27 / 28 | 27 / 28 / 28 | 0 / +1 / 0 | No |
| - over 10 ml, of 20 | 20 / 20 / 20 | 19 / 19 / 19 | -1 / -1 / -1 | Yes |
| False-positive lesions per scan | 2.1 / 3.3 / 3.6 | 1.3 / 2.1 / 2.6 | -0.8 / -1.2 / -1.0 | Yes |
| Burden error, median (ml) | 1.8 / 2.8 / 2.9 | 3.5 / 2.9 / 3.5 | +1.6 / +0.1 / +0.6 | Yes |
| Burden error, mean (ml) | 15.0 / 27.6 / 21.9 | 17.9 / 14.2 / 12.6 | +2.9 / -13.4 / -9.2 | No |

![Tumour Dice and small-lesion detection for each training run](figures/seed_runs.png)

- **How much does the seed matter?** Mean tumour Dice moves by 0.01 to 0.02 between runs of one model. Small-lesion
  detection (up to 6 of 42) and mean burden error (up to 12.6 ml) move much more, so a single run says little about them.
- **Are the models different?** On tumour Dice they cannot be told apart. The average gap (0.006) is smaller than the
  movement between seeds, and its sign changes. On validation 2.5D was ahead with every seed (by 0.02 to 0.05), which did not carry over to test.
- **The detection difference depends on the size filter.** 2.5D detects fewer lesions and raises fewer false alarms with every
  seed, but for seeds 0 and 1 its filter was also stricter. In an extra check with 0.1 ml for all runs, 2.5D
  detects 71 / 68 / 63 lesions against 68 / 68 / 72. Neither detection nor false positives then point the same way for every seed.
- **One consistent difference:** every 2D run finds the same 10.8 ml lesion that every 2.5D run misses. That is a single lesion.

Three runs show the rough size of the movement, not a confidence interval. The brackets in the first table answer a different
question: they show how results would vary with other *scans*, while the seeds show variation between *training runs*.

## Can the trained models be combined?

Six ways of averaging the runs' predictions were compared on validation. The best averages the three 2.5D runs, each
also applied to the scan rotated by 10 degrees both ways. It was then scored on the test set once.

| Test set | Headline (2.5D, seed 0) | Three single 2.5D runs | Combined |
|---|---|---|---|
| Tumour Dice, mean | 0.616 | 0.616 / 0.621 / 0.638 | **0.651** |
| Lesions detected, of 92 | 62 | 62 / 68 / 67 | 68 |
| False-positive lesions per scan | 1.3 | 1.3 / 2.1 / 2.6 | 1.2 |
| Burden error, mean (ml) | 17.9 | 17.9 / 14.2 / 12.6 | 12.2 |
| Burden error, median (ml) | 3.5 | 3.5 / 2.9 / 3.5 | 2.9 |

- **Tumour Dice improves modestly:** +0.035 [0.014, 0.054] over the headline model, with the interval taken over scans. The
  combination also scores above each single run.
- **It is not better at finding small lesions.** It detects more than the headline model only because its size filter is looser
  (0.05 ml against 0.2 ml). With 0.1 ml for both, it finds 65 lesions against 71, with 1.1 false alarms per scan against 1.8.
- **Most of the gain is from averaging seeds.** Without rotations, the three 2.5D runs already reach 0.644, and the three
  2D runs 0.648.
- **Secondary result.** It was planned after the first test results were known, and needs nine predictions per scan instead of one.

## Data and split

- The 131 labelled LiTS volumes, as packaged in Medical Segmentation Decathlon Task03. The official
  test labels are not public, so the test set here is my own split.
- **100 training / 15 validation / 16 test scans**, seed 0, stratified on whether there is tumour, saved
  in [`splits/`](splits/split_seed0.json).
- Tumour is only 0.12% of voxels in the training scans; liver, including tumour, is 2.2%.

**Repeat scans.** LiTS identifies scans, not patients. Comparing anatomy between all pairs
([`find_repeat_scans.py`](scripts/find_repeat_scans.py)) suggested that some scans show the same person; the
closest matches are mostly consecutively numbered. A naive split could put one patient in both training
and test. All 18 suspected repeats (8 groups) are therefore kept in training. This is a judgement from
images, not patient records, so some repeats may remain undetected.

## Method

- **Preprocessing:** clip to [-100, 400] HU; resample to 1.0 x 1.0 mm in-plane and 2.5 mm between slices.
- **Model:** 2D U-Net, 5 levels, 7.8 million parameters. Input is 1 slice, or 5 adjacent slices for 2.5D.
- **Training:** 30,000 steps of 16 patches (256 x 256); half centred on tumour, a quarter on liver, a
  quarter anywhere. Cross-entropy plus Dice loss, AdamW, learning rate 0.001 decaying to zero.
- **Selection, on validation only:** checkpoint by the mean of liver and tumour Dice; minimum predicted
  lesion size by lesion F1; preferred model by tumour Dice.
- **Scoring:** predictions are resampled back and scored at the original scan resolution.

**Definitions.** *Liver* includes tumour. A *lesion* is a 26-connected component. *Detected* means lesion Dice
above 0.1. A *false positive* is a predicted component touching no true lesion. If one prediction covers
several lesions, each voxel is assigned to the nearest one.

## Limitations

- **Small test set.** With 16 scans the intervals are wide, and a few scans with many lesions dominate the
  pooled detection rate.
- **No external validation.** LiTS pools seven clinical sites, but training and test scans come from the same collection.
- **The size filter costs small lesions.** Predicted regions under 0.2 ml are removed, and 19 of the 92
  true lesions are smaller than that; four of them were detected.
- **Contrast phase is not in the files used,** so its effect cannot be examined.
- **One set of annotations.** Disagreement between readers cannot be separated from model error, which matters most
  for small lesions.
- **Limited depth context.** The model sees at most five slices.
- **Three training runs per model.** This gives only a rough idea of the spread between seeds. All runs share one data split.
- **The test set was used more than once.** The extra runs and the combined model were scored after the first test results were known.
  Their settings were fixed on validation, but they are not an independent confirmation.
- **Single time point.** Per-lesion change over time would also need registration and lesion matching.
- LiTS mixes primary and secondary liver tumours. Nothing here shows performance on any one tumour type.

This is a research exercise, not a clinical tool.

## Run it

Needs Python 3.12, an NVIDIA GPU with 8 GB, and about 60 GB of free disk. Training takes about 1 hour 40
minutes per model on a laptop RTX 4060. If interrupted, rerun the same command to resume.

```
pip install -r requirements.txt
pytest
python scripts/download.py
python -m ctliver.data
python -m ctliver.train --name unet2d --slices 1
python -m ctliver.train --name unet25d --slices 5
python -m ctliver.evaluate predict --name unet2d --split val
python -m ctliver.evaluate predict --name unet25d --split val
python -m ctliver.evaluate select
python -m ctliver.evaluate predict --name ceiling --split test
python -m ctliver.evaluate predict --name unet2d --split test
python -m ctliver.evaluate predict --name unet25d --split test
python -m ctliver.evaluate score --split test
python -m ctliver.figures
```

For the repeat runs and the combined model (four more trainings):

```
python -m ctliver.train --name unet2d_s1 --slices 1 --seed 1
python -m ctliver.train --name unet25d_s1 --slices 5 --seed 1
python -m ctliver.train --name unet2d_s2 --slices 1 --seed 2
python -m ctliver.train --name unet25d_s2 --slices 5 --seed 2
python -m ctliver.seeds predict --split val
python -m ctliver.seeds select
python -m ctliver.seeds predict --split test
python -m ctliver.seeds score
python -m ctliver.seeds summary
python -m ctliver.figures
```

The committed results lock the test set: to rerun from scratch, delete `results/*_test.json` first, and for the repeat
runs all of `results/seeds_*.json` and the `_val.json` files of the new runs. Seeds are fixed, but
GPU arithmetic is not fully deterministic, so expect small differences. Per-scan and per-lesion numbers are in [`results/`](results).

## Data source

Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, [arXiv:1901.04056](https://arxiv.org/abs/1901.04056).
Antonelli et al., *The Medical Segmentation Decathlon*, [arXiv:2106.05735](https://arxiv.org/abs/2106.05735).
The scans are not redistributed here and have their own licence; check it before reuse.

## Licence

The code is under the [MIT licence](LICENSE). This does not cover the LiTS scans.
