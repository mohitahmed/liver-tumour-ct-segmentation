# Liver and liver-tumour segmentation in CT, evaluated lesion by lesion

A small, reproducible U-Net project on the public LiTS data. The network is deliberately plain. The
point is the evaluation: a single mean Dice hides whether individual lesions are found, how wrong
the total tumour burden is, and how performance changes with lesion size. This project measures all three.

**Main findings** (16 held-out scans, 92 lesions)

- **Small lesions are mostly missed.** The model finds 46 of 50 lesions of 1 ml or more, but only
  16 of 42 below 1 ml. A mean tumour Dice of 0.62 does not show this.
- **Resampling is not the main cause.** Passing the *ground truth* through the same preprocessing
  still leaves 40 of the 42 small lesions detectable.
- **Extra slices did not improve Dice.** Five-slice (2.5D) input looked better on validation (tumour
  Dice 0.60 against 0.55), but not on test (0.62 for both).
- **Burden is usually close but occasionally far off.** The median error is 3.5 ml, the mean 17.9 ml.

![Dice against lesion volume](figures/dice_vs_lesion_volume.png)

## Results on the test set

The 2.5D model was chosen on validation, before the test set was used, so it is the headline result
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
alarms, but part of that is its stricter size filter (0.2 ml against 0.1 ml, both set on validation).
Each model was trained once, so differences between training runs are not measured.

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
- **Limited depth context.** The model sees at most five slices, and there was one training run per model.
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

The committed results lock the test set: to rerun from scratch, delete `results/*_test.json` first. Seeds are fixed, but
GPU arithmetic is not fully deterministic, so expect small differences. Per-scan and per-lesion numbers are in [`results/`](results).

## Data source

Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, [arXiv:1901.04056](https://arxiv.org/abs/1901.04056).
Antonelli et al., *The Medical Segmentation Decathlon*, [arXiv:2106.05735](https://arxiv.org/abs/2106.05735).
The scans are not redistributed here and have their own licence; check it before reuse.

## Licence

The code is under the [MIT licence](LICENSE). This does not cover the LiTS scans.
