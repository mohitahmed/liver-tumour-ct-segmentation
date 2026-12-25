# Further details

Material behind the short version in the [README](../README.md).

## More on the test results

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

![Predicted and true tumour burden](../figures/tumour_burden.png)

The mean true burden is 99.8 ml. The mean error (bias) is -8.6 ml, with 95% limits of agreement from -67.9 to 50.6 ml;
for the 2D model it is -10.4 ml, from -68.9 to 48.1. In the worst relative failure, a 20 ml burden was predicted as 61 ml.
The largest burdens tend to be underestimated.

![Best and worst cases](../figures/best_worst_cases.png)

Best and worst test scans by tumour Dice. In the worst, a single 0.7 ml low-contrast lesion is missed and
a different spot is marked.

![Training curves](../figures/training_curves.png)

Dots mark the checkpoints used. Validation tumour Dice moves by about 0.05 between checks. That is
as large as the gap between the models, which is why the validation advantage was not trusted.

## Repeat scans

LiTS identifies scans, not patients. Comparing anatomy between all pairs
([`find_repeat_scans.py`](../scripts/find_repeat_scans.py)) suggested that some scans show the same person; the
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

## Run it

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
python -m ctliver.render
python -m scripts.check_voxel_size
```

Then follow [the commands for the repeat runs and the combined model](seeds-and-combined-model.md#run-it), and finish with
`python -m ctliver.surface`, which also scores the combined model.

The committed results lock the test set: to rerun from scratch, delete `results/*_test.json` first, and for the repeat
runs all of `results/seeds_*.json` and the `_val.json` files of the new runs. Seeds are fixed, but
GPU arithmetic is not fully deterministic, so expect small differences.
