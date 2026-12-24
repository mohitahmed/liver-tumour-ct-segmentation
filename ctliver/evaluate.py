"""Predict and score at the original scan resolution.

python -m ctliver.evaluate predict --name unet2d --split val
python -m ctliver.evaluate select                  # fixes post-processing and the preferred model
python -m ctliver.evaluate predict --name unet2d --split test
python -m ctliver.evaluate score --split test
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from tqdm import tqdm

from .data import CACHE, RAW, load_nifti, load_split, resample_labels
from .inference import load_model, segment
from .metrics import CONN, dice, lesion_table, volume_ml

MODELS = ("unet2d", "unet25d")
CEILING = "ceiling"  # ground truth sent through the working grid and back
BINS = {"<1 ml": (0, 1), "1-10 ml": (1, 10), ">10 ml": (10, np.inf)}
MIN_ML = (0, 0.05, 0.1, 0.2, 0.5)
SELECTION = Path("results/selection.json")


def pred_path(name, case):
    return Path("outputs") / name / "pred" / f"{case}.npz"


def predict(name, split):
    cases = load_split()[split]
    if split == "test" and name != CEILING:
        assert SELECTION.exists(), "choose everything on validation first (select)"
        assert not Path(f"results/{name}_test.json").exists(), "the test set is scored once"
    if name != CEILING:
        model, ckpt = load_model(f"outputs/{name}/best.pt")
    meta = json.loads((CACHE / "meta.json").read_text())
    for c in tqdm(cases):
        if pred_path(name, c).exists():  # finished before an interruption
            continue
        shape = meta[c]["shape"]
        if name == CEILING:
            pred = resample_labels(np.load(CACHE / f"{c}_label.npy"), shape)
        else:
            pred = segment(model, np.load(CACHE / f"{c}_image.npy"), ckpt["slices"], shape)
        pred_path(name, c).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_path(name, c), pred=pred)


def remove_small(label, spacing, min_ml):
    """Relabel predicted tumour components smaller than `min_ml` as liver."""
    boxes = ndimage.find_objects((label == 2).astype(np.uint8))
    out = label.copy()
    if boxes:
        region = out[boxes[0]]  # a view: only the tumour's bounding box needs labelling
        lab, n = ndimage.label(region == 2, CONN)
        small = np.bincount(lab.ravel(), minlength=n + 1) * np.prod(spacing) / 1000 < min_ml
        small[0] = False
        region[small[lab]] = 1
    return out


def score_case(case, pred, gt, spacing):
    lesions, fps = lesion_table(pred == 2, gt == 2, spacing)
    has_tumour = bool((gt == 2).any())
    return dict(case=case, liver_dice=dice(pred >= 1, gt >= 1),
                tumour_dice=dice(pred == 2, gt == 2) if has_tumour else float("nan"),
                has_tumour=has_tumour, lesions=lesions, fp_ml=fps,
                true_ml=volume_ml(gt == 2, spacing), pred_ml=volume_ml(pred == 2, spacing))


def interval(rows, statistic, n=2000):
    """95% bootstrap interval, resampling patients (lesions in one patient are not independent)."""
    rng = np.random.default_rng(0)
    v = [statistic([rows[i] for i in rng.integers(len(rows), size=len(rows))]) for _ in range(n)]
    return [float(q) for q in np.nanpercentile(v, [2.5, 97.5])]


def nanmean(v):
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def mean_liver(rows):
    return nanmean([r["liver_dice"] for r in rows])


def mean_tumour(rows):
    return nanmean([r["tumour_dice"] for r in rows])


def sensitivity(rows, key="detected"):
    hits = [l[key] for r in rows for l in r["lesions"]]
    return float(np.mean(hits)) if hits else float("nan")


def fp_rate(rows):
    return float(np.mean([len(r["fp_ml"]) for r in rows]))


def lesion_f1(rows):
    hits = [l["detected"] for r in rows for l in r["lesions"]]
    tp, fn, fp = sum(hits), len(hits) - sum(hits), sum(len(r["fp_ml"]) for r in rows)
    return 2 * tp / (2 * tp + fn + fp)


def summarise(rows):
    out = {"patients": len(rows)}
    for key, stat in (("liver_dice", mean_liver), ("tumour_dice", mean_tumour)):
        v = np.array([r[key] for r in rows])
        v = v[~np.isnan(v)]
        out[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        median=float(np.median(v)), n=len(v), ci=interval(rows, stat))
    lesions = [l for r in rows for l in r["lesions"]]
    out["lesions"] = len(lesions)
    out["sensitivity"] = dict(mean=sensitivity(rows), ci=interval(rows, sensitivity))
    out["sensitivity_any_overlap"] = sensitivity(rows, "overlap")
    out["fp_per_patient"] = dict(mean=fp_rate(rows), ci=interval(rows, fp_rate))
    out["lesion_f1"] = lesion_f1(rows)
    out["bins"] = {}
    for name, (lo, hi) in BINS.items():
        inside = [l for l in lesions if lo <= l["volume_ml"] < hi]
        out["bins"][name] = dict(
            n=len(inside), detected=sum(l["detected"] for l in inside),
            sensitivity=nanmean([l["detected"] for l in inside]),
            mean_dice=nanmean([l["dice"] for l in inside]),
            mean_dice_if_detected=nanmean([l["dice"] for l in inside if l["detected"]]))
    err = np.array([r["pred_ml"] - r["true_ml"] for r in rows])
    sd = float(err.std(ddof=1)) if len(err) > 1 else 0.0
    out["burden"] = dict(mae_ml=float(abs(err).mean()), median_ae_ml=float(np.median(abs(err))),
                         bias_ml=float(err.mean()), limits_ml=[float(err.mean() - 1.96 * sd), float(err.mean() + 1.96 * sd)],
                         mean_true_ml=float(np.mean([r["true_ml"] for r in rows])))
    free = [r for r in rows if not r["has_tumour"]]
    out["tumour_free"] = dict(patients=len(free), with_false_alarm=sum(r["pred_ml"] > 0 for r in free),
                              false_volume_ml=[r["pred_ml"] for r in free if r["pred_ml"] > 0])
    return out


def score(names, split, min_mls):
    """{name: {min_ml: rows}}, reading each ground truth only once."""
    rows = {n: {m: [] for m in min_mls[n]} for n in names}
    for c in tqdm(load_split()[split]):
        gt, spacing = load_nifti(RAW / "labelsTr" / f"{c}.nii.gz")
        gt = gt.astype(np.uint8)
        for n in names:
            pred = np.load(pred_path(n, c))["pred"]
            for m in min_mls[n]:
                rows[n][m].append(score_case(c, remove_small(pred, spacing, m) if m else pred, gt, spacing))
    return rows


def write(name, split, min_ml, rows):
    Path(f"results/{name}_{split}.json").write_text(
        json.dumps(dict(name=name, split=split, min_ml=min_ml, summary=summarise(rows), patients=rows), indent=1))


def select():
    """On validation only: smallest-lesion filter per model by lesion F1, then model by tumour Dice."""
    names = [n for n in MODELS if Path(f"outputs/{n}/best.pt").exists()]
    rows = score(names, "val", {n: MIN_ML for n in names})
    chosen = {}
    for n in names:
        f1 = {m: lesion_f1(rows[n][m]) for m in MIN_ML}
        m = max(MIN_ML, key=f1.get)
        chosen[n] = dict(min_ml=m, lesion_f1_by_min_ml=f1, tumour_dice=mean_tumour(rows[n][m]))
        write(n, "val", m, rows[n][m])
    preferred = max(names, key=lambda n: chosen[n]["tumour_dice"])
    SELECTION.write_text(json.dumps(dict(preferred=preferred, models=chosen), indent=1))
    print(SELECTION.read_text())


def paired_difference(a, b, statistic):
    """b minus a with a patient-level bootstrap interval on the same patients."""
    pairs = list(zip(a, b))
    diff = lambda p: statistic([y for _, y in p]) - statistic([x for x, _ in p])
    return dict(difference=diff(pairs), ci=interval(pairs, diff))


def final(split):
    chosen = json.loads(SELECTION.read_text())["models"]
    names = [*chosen, CEILING]
    min_ml = {**{n: chosen[n]["min_ml"] for n in chosen}, CEILING: 0}
    rows = score(names, split, {n: (min_ml[n],) for n in names})
    for n in names:
        write(n, split, min_ml[n], rows[n][min_ml[n]])
        print(n, json.dumps(summarise(rows[n][min_ml[n]]), indent=1))
    if len(chosen) == 2:
        a, b = (rows[n][min_ml[n]] for n in chosen)
        out = {k: paired_difference(a, b, f) for k, f in
               dict(liver_dice=mean_liver, tumour_dice=mean_tumour, sensitivity=sensitivity, fp_per_patient=fp_rate).items()}
        Path(f"results/comparison_{split}.json").write_text(json.dumps(dict(order=[*chosen], **out), indent=1))
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["predict", "select", "score"])
    p.add_argument("--name", choices=[*MODELS, CEILING])
    p.add_argument("--split", choices=["val", "test"])
    a = p.parse_args()
    if a.action == "predict":
        predict(a.name, a.split)
    elif a.action == "select":
        select()
    else:
        final(a.split)
