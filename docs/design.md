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
