# Liver and liver-tumour segmentation in CT, evaluated lesion by lesion

A small, reproducible U-Net project on the public LiTS data. The network is deliberately plain; the point is the
evaluation. A single mean Dice hides whether individual lesions are found, how wrong the total tumour burden is, and
how performance changes with lesion size. This project measures all three.

![3D view of a liver with found, missed and false-positive lesions](figures/lesions_3d.png)

*One test scan (tumour Dice 0.71, close to the median). True lesions are blue if the model found them and red if it
missed them. Yellow is a predicted lesion that does not exist. All ten missed lesions are under 0.2 ml.*

## Main findings

On 16 held-out scans with 92 lesions:

- **Small lesions are often missed.** The main model finds 46 of 50 lesions of 1 ml or more, but only 16 of 42 below
  1 ml. A mean tumour Dice of 0.62 does not show this.
- **Resampling is not the main cause.** Passing the *ground truth* through the same preprocessing still leaves 40 of the
  42 small lesions detectable.
- **Extra slices did not improve Dice.** Five-slice (2.5D) input looked better on validation, but not on test. Training
  each model three times [gave the same answer](docs/seeds-and-combined-model.md).
- **Averaging three training runs helped a little.** Tumour Dice rose from 0.62 to 0.65, in a
  [later, secondary analysis](docs/seeds-and-combined-model.md#can-the-trained-models-be-combined).
- **Burden is usually close but occasionally far off.** The median error is 3.5 ml, the mean 17.9 ml.

## Results on the test set

The 2.5D model was chosen on validation before the test set was used, so it is the headline result even though the 2D
model did as well on test. Brackets are 95% bootstrap intervals over scans.

| | **2.5D (chosen)** | 2D baseline | Ceiling* |
|---|---|---|---|
| Liver Dice, mean ± SD | **0.965 ± 0.010** | 0.964 ± 0.009 | 0.992 |
| Tumour Dice, mean ± SD | **0.616 ± 0.299** [0.46, 0.75] | 0.621 ± 0.285 [0.47, 0.76] | 0.924 |
| Tumour Dice, median | **0.705** | 0.716 | 0.945 |
| Liver surface Dice, mean ± SD | **0.891 ± 0.057** | 0.887 ± 0.056 | 1.000 |
| Tumour surface Dice, mean ± SD | **0.639 ± 0.318** [0.48, 0.79] | 0.639 ± 0.278 [0.50, 0.77] | 0.997 |
| Lesions detected | **62 of 92 (67% [59, 81])** | 68 of 92 (74% [66, 89]) | 90 of 92 |
| - under 1 ml | **16 of 42** | 21 of 42 | 40 of 42 |
| - 1 to 10 ml | **27 of 30** | 27 of 30 | 30 of 30 |
| - over 10 ml | **19 of 20** | 20 of 20 | 20 of 20 |
| False-positive lesions per scan | **1.3** [0.5, 2.4] | 2.1 [1.1, 3.2] | 0 |
| Burden error, mean / median | **17.9 / 3.5 ml** | 15.0 / 1.8 ml | 0.6 / 0.3 ml |

\* Ground truth resampled to the working grid and back: the best score this preprocessing allows.

Dice measures overlap. Surface Dice is the share of the predicted and true edges that lie within 2.5 mm of each other. That
tolerance is the largest step of the working grid, and was [fixed before scoring](docs/design.md#surface-dice).
The liver scores 0.965 on overlap but 0.89 on edges: about a tenth of its edge is more than 2.5 mm off, which Dice alone hides.

![Dice against lesion volume](figures/dice_vs_lesion_volume.png)

More results, including the best and worst cases, are in [docs/details.md](docs/details.md).

## Data and method

- **Data:** the 131 labelled LiTS volumes, as packaged in Medical Segmentation Decathlon Task03. The official test labels
  are not public, so the test set is my own split: [100 training, 15 validation and 16 test scans](splits/split_seed0.json).
- **Repeat scans:** some scans appear to show the same person. All 18 suspected repeats are
  [kept in training](docs/details.md#repeat-scans), so that no patient is knowingly in both training and test.
- **Model:** a 2D U-Net with 7.8 million parameters, taking 1 slice or 5 adjacent slices (2.5D), on a grid of 1.0 x 1.0 x 2.5 mm.
- **Selection:** checkpoint, minimum lesion size and preferred model were chosen on validation only.
- **Scoring:** at the original scan resolution. A lesion counts as detected if its Dice is above 0.1.

Training settings and exact definitions are in [docs/details.md](docs/details.md#method).

## Limitations

- **Small test set.** With 16 scans the intervals are wide, and a few scans with many lesions dominate the detection rate.
- **Some voxel sizes are wrong in the source files.** Twenty scans, three of them in the test set, claim voxels of exactly
  1 x 1 x 1 mm. This looks like a placeholder: 19 of the 20 livers come out shorter than in any other scan. Volumes (ml) and
  distances (mm) are therefore unreliable for these three test scans, which hold 28 of the 92 lesions. In the other 13, the
  model finds 15 of 31 lesions under 1 ml and all 33 larger ones
  ([check](results/voxel_size_check.json)).
- **No external validation.** Training and test scans come from the same collection.
- **The size filter costs small lesions.** Predicted regions under 0.2 ml are removed, and 19 of the 92 true lesions are
  smaller than that.
- **One set of annotations.** Disagreement between readers cannot be separated from model error.
- **Limited depth context.** The model sees at most five slices.
- **Three training runs per model, one data split.** This gives only a rough idea of the spread between runs.
- **The test set was used more than once.** The extra runs, the combined model and surface Dice came after the first test
  results were known. Their settings were fixed beforehand, but they are not an independent confirmation.
- **Contrast phase and tumour type are not in the files used,** so their effect cannot be examined.

This is a research exercise, not a clinical tool.

## Run it

Needs Python 3.12, an NVIDIA GPU with 8 GB, and about 60 GB of free disk. Training takes about 1 hour 40 minutes per model
on a laptop RTX 4060, and resumes if interrupted.

```
pip install -r requirements.txt
pytest
python scripts/download.py
python -m ctliver.data
python -m ctliver.train --name unet25d --slices 5
```

The [full list of commands](docs/details.md#run-it) covers both models, scoring and figures. Per-scan and per-lesion
numbers are in [`results/`](results).

## Data source and licence

Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, [arXiv:1901.04056](https://arxiv.org/abs/1901.04056).
Antonelli et al., *The Medical Segmentation Decathlon*, [arXiv:2106.05735](https://arxiv.org/abs/2106.05735).

The code is under the [MIT licence](LICENSE). The scans are not redistributed here and have their own licence; check it before reuse.
