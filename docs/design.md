# Design and plan

**Intent.** A small, careful, reproducible CT segmentation project.
The point is lesion-aware evaluation, not the architecture.

**Non-goals.** State of the art, the LiTS server, registration, transformers.
**Anti-goals.** Leakage between patients, inflated Dice, any number in the README that was not measured.

## Approaches considered

| Option | Trade-off | Decision |
|---|---|---|
| Kaggle notebooks | Free GPU, but session limits and an account | Fallback |
| Local RTX 4060 (8 GB), PyTorch package | Resumable and testable; rules out large 3D patches | **Chosen** |
| 3D patches for stage 2 | Tight on 8 GB, slower | Not chosen: 5-slice 2.5D input instead |

## Decisions

- **Data:** MSD Task03_Liver, the 131 labelled LiTS training volumes.
- **Split:** 100/15/16 scans, fixed seed, stratified on whether there is tumour. Committed.
- **Repeat scans:** LiTS does not label them, but anatomy shows that several scans share a patient
  (`scripts/find_repeat_scans.py`). All suspected repeats are kept in training.
- **Grid:** HU clipped to [-100, 400]; resampled to 2.5 x 1.0 x 1.0 mm (z, y, x).
- **Metrics grid:** predictions are resampled back and scored at the *original* resolution.
- **Resampling ceiling:** ground truth sent through the same round trip is scored too. It bounds
  how much small-lesion loss is due to the working grid rather than the network.
- **Models:** the same 2D U-Net with 1 input slice (baseline) or 5 adjacent slices (2.5D).
- **Liver** means liver including tumour (label >= 1), the usual LiTS convention.
- **Tumour Dice** is averaged over patients who have tumour. Tumour-free patients are reported
  separately, by false-positive lesions and volume.
- **Lesion** = 26-connected component. Predicted voxels are assigned to the nearest true lesion, so
  one predicted blob covering two lesions is not counted in full against both.
- **Detected** = lesion Dice > 0.1 (primary); any overlap is also reported.
- **False positive** = predicted component touching no true lesion.
- **Selection:** checkpoint, post-processing and preferred model are chosen on validation only.
  Both models are then scored on the test set in one final pass.

## Tasks

1. `metrics.py`, test-first
2. `data.py`: split, resampling, cache, patch sampling
3. `model.py`, `train.py`: resumable training
4. `inference.py`, `evaluate.py`
5. Train both models, choose on validation, run the test set once
6. `figures.py`, README, clean-up reminder

## Extra seeds

**Planned on 25 December 2026, after the seed 0 test results were known and published in the README.** This
section was committed before any of the extra training runs started.

Each model was trained once, so the difference between 2D and 2.5D could be luck of the random seed. Both
models are therefore trained again with seeds 1 and 2, giving three runs of each.

**Questions**

1. How much do the results move when only the random seed changes?
2. Is the gap between 2D and 2.5D larger than that movement?

"The models cannot be told apart" is an acceptable answer.

**Rules**

- Nothing is chosen or tuned using test results.
- The headline result stays the 2.5D seed 0 model, chosen on validation, even if another run scores higher.
- Every run is reported, including bad ones. The best seed is never presented as the result.
- Only the seed changes: same split (`split_seed0.json`), data, steps, learning rate and loss. The seed sets
  the initial weights, the patches drawn and the augmentation.
- Existing files in `results/` are not changed.
- For each new run the minimum lesion size is chosen on validation by lesion F1, from the same list of sizes,
  and committed (`results/seeds_selection.json`) before the test scans are predicted. Each run is scored on test once.

**Measures**, for every run on validation and test:

- mean tumour Dice
- lesions detected, in total and by size (under 1 ml, 1 to 10 ml, over 10 ml)
- false-positive lesions per scan
- median and mean tumour burden error

**Comparison:** 2.5D minus 2D for each measure and each seed, and whether the three differences point the same way.
With three runs, all values are shown; no confidence interval or p-value is computed across seeds.

**Extra check, same size filter:** the seed 0 models used different size filters (0.1 ml and 0.2 ml). All runs are
scored again with 0.1 ml. This is not the main result.

**Secondary analysis, seed ensemble:** the tumour and liver probabilities of the three seeds of one model are averaged
before taking the most likely class. This needs no new training and has no setting to tune except the size filter,
chosen on validation as above. It asks whether averaging away seed noise helps. It is reported whatever it shows,
separately from the single runs, and does not replace the headline.

**Improvement attempt** (added on 25 December 2026, before any extra run had started training). Six ways of combining the
trained models are compared on validation: the three 2D runs, the three 2.5D runs, or all six, each with and without
averaging over in-plane rotations of -10, 0 and +10 degrees (inside the range used in training). The one with the highest validation
tumour Dice is scored on the test set, once, and reported next to the headline whether or not it is better. The two
seed ensembles above are scored on test regardless. The test set had been seen before this was planned, and validation has only
15 scans, so this is a secondary result.


## Surface Dice

**Planned on 25 December 2026, after all Dice results were known, but before any surface distance had been computed.**
This section was committed before the metric was first run on any scan.

Dice measures overlap, so it says little about how far apart two edges are. Normalised surface Dice (NSD) is the share of
the two surfaces, predicted and true, that lies within a set tolerance of the other one.

- **Tolerance: 2.5 mm**, for liver and tumour. This is the largest step of the working grid (2.5 x 1.0 x 1.0 mm), so edge errors
  finer than the network can represent are not punished. It was not chosen from results, and no other tolerance will be tried.
- **Definition:** the surface is the set of voxel faces between inside and outside, weighted by area, so scans with thick
  slices are handled correctly. Distances are in mm, between face centres, at the original scan resolution.
- **Averaging** follows Dice: the mean over scans, leaving out scans without tumour for the tumour score. A scan with tumour
  but no predicted tumour scores 0.
- **Scored once on the test set**, from the saved predictions and with the published size filters: the headline 2.5D model,
  the 2D model, the combined model and the resampling ceiling. All four are reported. Nothing is selected with it, and the headline stays.
