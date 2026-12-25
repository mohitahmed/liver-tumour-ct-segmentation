"""Repeat runs with other training seeds, scored without touching the published seed 0 results.

The plan and its rules are in docs/design.md, "Extra seeds". Order of use, after training:

python -m ctliver.seeds predict --split val
python -m ctliver.seeds select            # fixes each size filter on validation; commit the result
python -m ctliver.seeds predict --split test
python -m ctliver.seeds score             # the test set, once
python -m ctliver.seeds summary
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import evaluate
from .data import CACHE, DEVICE, argmax_resampled, load_split
from .evaluate import (MIN_ML, MODELS, fp_rate, lesion_f1, mean_tumour, paired_difference, pred_path, sensitivity,
                       summarise)
from .inference import keep_largest_component, load_model, predict_probabilities

RESULTS = Path("results")
RUNS = {m: (m, f"{m}_s1", f"{m}_s2") for m in MODELS}  # position in the tuple is the seed
NEW_RUNS = [r for runs in RUNS.values() for r in runs[1:]]
ENSEMBLES = {f"{m}_ensemble": ((m,), False) for m in MODELS}  # name: (models averaged, rotations?)
CANDIDATES = {**ENSEMBLES, "all_ensemble": (MODELS, False)}
CANDIDATES |= {f"{n}_tta": (models, True) for n, (models, _) in CANDIDATES.items()}
ANGLES = (-10, 10)  # degrees, added to the unrotated view
SAME_FILTER_ML = 0.1


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def write_new(name, content):
    """Results are written once: an existing file is never replaced."""
    path = RESULTS / f"{name}.json"
    assert not path.exists(), f"{path} already exists and is not overwritten"
    path.write_text(json.dumps(content, indent=1))


def rotate(volume, degrees):
    """In-plane rotation of a (channel, z, y, x) tensor about the image centre, in float32."""
    h, w = volume.shape[-2:]
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    theta = torch.tensor([[cos, -sin * h / w, 0], [sin * w / h, cos, 0]], device=DEVICE)[None]
    grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
    out = torch.empty(volume.shape)
    for z in range(volume.shape[1]):  # slice by slice to bound GPU memory
        x = volume[:, z][None].to(DEVICE).float()
        out[:, z] = F.grid_sample(x, grid, padding_mode="border", align_corners=False)[0].cpu()
    return out


def average_probabilities(models, image, angles=(0,)):
    """Mean class probabilities over (model, slices) pairs and rotated views, on the working grid."""
    total = torch.zeros(3, *image.shape)  # added to in place: one map can take 0.7 GB
    for angle in angles:
        view = rotate(torch.from_numpy(np.array(image))[None], angle)[0].round().byte().numpy() if angle else image
        for model, slices in models:
            probs = predict_probabilities(model, view, slices)
            total += rotate(probs, -angle) if angle else probs
    return total.div_(len(models) * len(angles))


def predict_ensembles(names, split):
    models = {}
    for m in {m for n in names for m in CANDIDATES[n][0]}:
        loaded = [load_model(f"outputs/{run}/best.pt") for run in RUNS[m]]
        models[m] = [(model, ckpt["slices"]) for model, ckpt in loaded]
    meta = json.loads((CACHE / "meta.json").read_text())
    for c in tqdm(load_split()[split]):
        todo = [n for n in names if not pred_path(n, c).exists()]
        image, plain, turned = np.load(CACHE / f"{c}_image.npy"), {}, {}
        for m in {m for n in todo for m in CANDIDATES[n][0]}:
            plain[m] = average_probabilities(models[m], image).half()  # as precise as the network output
            if any(CANDIDATES[n][1] and m in CANDIDATES[n][0] for n in todo):
                extra = average_probabilities(models[m], image, ANGLES)
                turned[m] = extra.mul_(len(ANGLES)).add_(plain[m]).div_(1 + len(ANGLES)).half()
                del extra
        for n in todo:
            members, tta = CANDIDATES[n]
            probs = torch.zeros(3, *image.shape)
            for m in members:
                probs += (turned if tta else plain)[m] / len(members)
            pred = keep_largest_component(argmax_resampled(probs, meta[c]["shape"]))
            pred_path(n, c).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pred_path(n, c), pred=pred)


def test_names():
    """New runs, both seed ensembles, and the combination chosen on validation."""
    return list(dict.fromkeys([*NEW_RUNS, *ENSEMBLES, load("seeds_improved")["name"]]))


def check_test_allowed(name):
    path = RESULTS / "seeds_selection.json"
    assert path.exists() and name in load("seeds_selection"), "choose the size filter on validation first (select)"
    assert not (RESULTS / f"{name}_test.json").exists(), f"{name} was already scored on the test set"


def predict(split):
    names = test_names() if split == "test" else [*NEW_RUNS, *CANDIDATES]
    if split == "test":
        for n in names:
            check_test_allowed(n)
    for n in NEW_RUNS:
        evaluate.predict(n, split)
    predict_ensembles([n for n in names if n in CANDIDATES], split)


def measures(summary):
    """The planned measures, from the output of `summarise`."""
    bins = summary["bins"]
    return {"tumour_dice": summary["tumour_dice"]["mean"],
            "detected": sum(b["detected"] for b in bins.values()),
            **{f"detected {k}": b["detected"] for k, b in bins.items()},
            "fp_per_scan": summary["fp_per_patient"]["mean"],
            "burden_error_median_ml": summary["burden"]["median_ae_ml"],
            "burden_error_mean_ml": summary["burden"]["mae_ml"]}


def check_reproduces(name, split, rows):
    """Scoring a published run again must give exactly the published per-scan numbers."""
    assert json.dumps(rows) == json.dumps(load(f"{name}_{split}")["patients"]), f"{name} {split} not reproduced"


def score_all(split, filters):
    """Score new runs and ensembles with `filters[name]`, and everything with the shared filter."""
    published = {m: load(f"{m}_{split}")["min_ml"] for m in MODELS}
    wanted = {n: sorted({*f, SAME_FILTER_ML}) for n, f in {**{m: (v,) for m, v in published.items()}, **filters}.items()}
    rows = evaluate.score(list(wanted), split, wanted)
    for m in MODELS:
        check_reproduces(m, split, rows[m][published[m]])
    same = {n: measures(summarise(r[SAME_FILTER_ML])) for n, r in rows.items()}
    return rows, dict(min_ml=SAME_FILTER_ML, runs=same)


def select():
    """On validation only: the size filter with the best lesion F1, as for the seed 0 models."""
    assert not (RESULTS / "seeds_selection.json").exists(), "the size filters are already fixed"
    names = [*NEW_RUNS, *CANDIDATES]
    rows, same = score_all("val", {n: MIN_ML for n in names})
    chosen = {}
    for n in names:
        f1 = {m: lesion_f1(rows[n][m]) for m in MIN_ML}
        m = max(MIN_ML, key=f1.get)
        chosen[n] = dict(min_ml=m, lesion_f1_by_min_ml=f1, tumour_dice=mean_tumour(rows[n][m]))
    for n in names:
        write_run(n, "val", chosen[n]["min_ml"], rows[n][chosen[n]["min_ml"]])
    write_new("seeds_same_filter_val", same)
    dice = {n: chosen[n]["tumour_dice"] for n in CANDIDATES}
    write_new("seeds_improved", dict(name=max(dice, key=dice.get), validation_tumour_dice=dice))
    write_new("seeds_selection", chosen)
    print(json.dumps(chosen, indent=1))


def write_run(name, split, min_ml, rows):
    write_new(f"{name}_{split}", dict(name=name, split=split, min_ml=min_ml, summary=summarise(rows), patients=rows))


def score():
    names = test_names()
    for n in names:
        check_test_allowed(n)
    chosen = {n: load("seeds_selection")[n]["min_ml"] for n in names}
    rows, same = score_all("test", {n: (m,) for n, m in chosen.items()})
    for n, m in chosen.items():
        write_run(n, "test", m, rows[n][m])
    write_new("seeds_same_filter_test", same)


def compare(per_run):
    """All runs side by side, and 2.5D minus 2D for each seed. No statistics across three runs."""
    out = {}
    for key in per_run[MODELS[0]]:
        a, b = ([per_run[r][key] for r in RUNS[m]] for m in MODELS)
        diff = [y - x for x, y in zip(a, b)]
        out[key] = {**dict(zip(MODELS, (a, b))),
                    "difference_by_seed": diff, "mean_difference": float(np.mean(diff)),
                    "same_direction": all(d > 0 for d in diff) or all(d < 0 for d in diff),
                    "range_across_seeds": {m: max(v) - min(v) for m, v in zip(MODELS, (a, b))},
                    "models_overlap": max(min(a), min(b)) <= min(max(a), max(b))}
    return out


def summary():
    """Everything the README quotes about seeds, computed from files in results/ only."""
    out = {"order": "values are listed by seed: 0, 1, 2; differences are 2.5D minus 2D"}
    singles = [r for runs in RUNS.values() for r in runs]
    for split in ("val", "test"):
        files = {n: load(f"{n}_{split}") for n in [*singles, *ENSEMBLES]}
        per_run = {n: measures(f["summary"]) for n, f in files.items()}
        same = load(f"seeds_same_filter_{split}")
        out[split] = dict(
            lesions={k: b["n"] for k, b in files[MODELS[0]]["summary"]["bins"].items()},
            min_ml={n: f["min_ml"] for n, f in files.items()},
            comparison=compare(per_run),
            same_filter=dict(min_ml=same["min_ml"], comparison=compare(same["runs"]),
                             ensembles={n: same["runs"][n] for n in ENSEMBLES}),
            ensembles={n: per_run[n] for n in ENSEMBLES})
    name = load("seeds_improved")["name"]
    out["improved"] = dict(name=name, headline="unet25d")
    for split in ("val", "test"):
        base, new = (load(f"{n}_{split}") for n in ("unet25d", name))
        out["improved"][split] = dict(
            headline=measures(base["summary"]), improved=measures(new["summary"]),
            difference={k: paired_difference(base["patients"], new["patients"], f) for k, f in
                        dict(tumour_dice=mean_tumour, sensitivity=sensitivity, fp_per_scan=fp_rate).items()})
    (RESULTS / "seeds_summary.json").write_text(json.dumps(out, indent=1))  # derived, so it may be rebuilt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["predict", "select", "score", "summary"])
    p.add_argument("--split", choices=["val", "test"])
    a = p.parse_args()
    if a.action == "predict":
        assert a.split, "predict needs --split"
        predict(a.split)
    else:
        dict(select=select, score=score, summary=summary)[a.action]()
