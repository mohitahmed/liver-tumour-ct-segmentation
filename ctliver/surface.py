"""Surface Dice on the test set, from the saved predictions: python -m ctliver.surface

The plan and the tolerance were fixed beforehand, see docs/design.md, "Surface Dice". Scored once.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import RAW, load_nifti, load_split
from .evaluate import CEILING, interval, nanmean, pred_path, remove_small
from .metrics import dice, surface_dice

TOLERANCE_MM = 2.5
MODELS = ("unet25d", "unet2d", "unet25d_ensemble_tta", CEILING)
OUT = Path("results/surface_dice_test.json")


def foreground(*labels):
    """Box around everything that is not background in any of the label volumes."""
    box = []
    for axes in ((1, 2), (0, 2), (0, 1)):
        used = np.flatnonzero(np.any([(label > 0).any(axes) for label in labels], axis=0))
        box.append(slice(used[0], used[-1] + 1))
    return tuple(box)


def score_case(case, published):
    """`published` maps each model to its size filter and Dice for this scan, which must be reproduced."""
    full, spacing = load_nifti(RAW / "labelsTr" / f"{case}.nii.gz")
    full = full.astype(np.uint8)
    out = {}
    for name, (min_ml, liver, tumour) in published.items():
        pred = np.load(pred_path(name, case))["pred"]
        box = foreground(pred, full)
        pred, gt = pred[box], full[box]
        pred = remove_small(pred, spacing, min_ml) if min_ml else pred
        assert dice(pred >= 1, gt >= 1) == liver, (name, case)
        has_tumour = bool((gt == 2).any())
        assert not has_tumour or dice(pred == 2, gt == 2) == tumour, (name, case)
        out[name] = dict(
            case=case, liver=surface_dice(pred >= 1, gt >= 1, spacing, TOLERANCE_MM),
            tumour=surface_dice(pred == 2, gt == 2, spacing, TOLERANCE_MM) if has_tumour else float("nan"))
    return out


def summarise(rows):
    out = {}
    for key in ("liver", "tumour"):
        v = np.array([r[key] for r in rows])
        v = v[~np.isnan(v)]
        out[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(np.median(v)), n=len(v),
                        ci=interval(rows, lambda r, key=key: nanmean([x[key] for x in r])))
    return out


def main():
    assert not OUT.exists(), "the test set is scored once"
    cases = load_split()["test"]
    files = {n: json.loads(Path(f"results/{n}_test.json").read_text()) for n in MODELS}
    published = [{n: (f["min_ml"], *(next(p for p in f["patients"] if p["case"] == c)[k]
                                     for k in ("liver_dice", "tumour_dice"))) for n, f in files.items()}
                 for c in cases]
    with ProcessPoolExecutor(2) as pool:  # two at a time: the largest scans need over 1 GB each
        scored = list(pool.map(score_case, cases, published))
    models = {n: [s[n] for s in scored] for n in MODELS}
    OUT.write_text(json.dumps(dict(
        tolerance_mm=TOLERANCE_MM, summary={n: summarise(r) for n, r in models.items()}, patients=models), indent=1))
    print(json.dumps({n: summarise(r) for n, r in models.items()}, indent=1))


if __name__ == "__main__":
    main()
