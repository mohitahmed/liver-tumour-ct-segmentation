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
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import evaluate
from .data import CACHE, argmax_resampled, load_split
from .evaluate import MIN_ML, MODELS, lesion_f1, mean_tumour, pred_path, summarise
from .inference import keep_largest_component, load_model, predict_probabilities

RESULTS = Path("results")
RUNS = {m: (m, f"{m}_s1", f"{m}_s2") for m in MODELS}  # position in the tuple is the seed
NEW_RUNS = [r for runs in RUNS.values() for r in runs[1:]]
ENSEMBLES = {f"{m}_ensemble": runs for m, runs in RUNS.items()}
SAME_FILTER_ML = 0.1


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def write_new(name, content):
    """Results are written once: an existing file is never replaced."""
    path = RESULTS / f"{name}.json"
    assert not path.exists(), f"{path} already exists and is not overwritten"
    path.write_text(json.dumps(content, indent=1))


def average_probabilities(models, image):
    """Mean class probabilities of several (model, slices) pairs on the working grid."""
    total = 0
    for model, slices in models:
        total = total + predict_probabilities(model, image, slices).float()
    return total / len(models)


def predict_ensemble(name, split):
    models = []
    for run in ENSEMBLES[name]:
        model, ckpt = load_model(f"outputs/{run}/best.pt")
        models.append((model, ckpt["slices"]))
    meta = json.loads((CACHE / "meta.json").read_text())
    for c in tqdm(load_split()[split]):
        if pred_path(name, c).exists():
            continue
        probs = average_probabilities(models, np.load(CACHE / f"{c}_image.npy"))
        pred = keep_largest_component(argmax_resampled(probs, meta[c]["shape"]))
        pred_path(name, c).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_path(name, c), pred=pred)


def check_test_allowed(name):
    path = RESULTS / "seeds_selection.json"
    assert path.exists() and name in load("seeds_selection"), "choose the size filter on validation first (select)"
    assert not (RESULTS / f"{name}_test.json").exists(), f"{name} was already scored on the test set"


def predict(split):
    names = [*NEW_RUNS, *ENSEMBLES]
    if split == "test":
        for n in names:
            check_test_allowed(n)
    for n in NEW_RUNS:
        evaluate.predict(n, split)
    for n in ENSEMBLES:
        predict_ensemble(n, split)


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
    names = [*NEW_RUNS, *ENSEMBLES]
    rows, same = score_all("val", {n: MIN_ML for n in names})
    chosen = {}
    for n in names:
        f1 = {m: lesion_f1(rows[n][m]) for m in MIN_ML}
        m = max(MIN_ML, key=f1.get)
        chosen[n] = dict(min_ml=m, lesion_f1_by_min_ml=f1, tumour_dice=mean_tumour(rows[n][m]))
    for n in names:
        write_run(n, "val", chosen[n]["min_ml"], rows[n][chosen[n]["min_ml"]])
    write_new("seeds_same_filter_val", same)
    write_new("seeds_selection", chosen)
    print(json.dumps(chosen, indent=1))


def write_run(name, split, min_ml, rows):
    write_new(f"{name}_{split}", dict(name=name, split=split, min_ml=min_ml, summary=summarise(rows), patients=rows))


def score():
    names = [*NEW_RUNS, *ENSEMBLES]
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
