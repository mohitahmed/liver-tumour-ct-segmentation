import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from ctliver import evaluate, seeds
from ctliver.data import DEVICE
from ctliver.inference import predict_probabilities
from ctliver.model import UNet

PUBLISHED = ["selection", "comparison_test", "ceiling_test"] + [
    f"{m}_{s}" for m in ("unet2d", "unet25d") for s in ("val", "test", "history")]


@pytest.fixture
def results(tmp_path, monkeypatch):
    """A copy of the published seed 0 results only."""
    for name in PUBLISHED:
        shutil.copy(f"results/{name}.json", tmp_path)
    monkeypatch.setattr(seeds, "RESULTS", tmp_path)
    return tmp_path


def add_runs(folder):
    """Stand-ins for the new runs: copies of the seed 0 files."""
    for split in ("val", "test"):
        same = {}
        for m in seeds.MODELS:
            data = json.loads((folder / f"{m}_{split}.json").read_text())
            for n in (*seeds.RUNS[m][1:], f"{m}_ensemble"):
                (folder / f"{n}_{split}.json").write_text(json.dumps({**data, "name": n}))
            for n in (*seeds.RUNS[m], f"{m}_ensemble"):
                same[n] = seeds.measures(data["summary"])
        (folder / f"seeds_same_filter_{split}.json").write_text(json.dumps({"min_ml": 0.1, "runs": same}))
    (folder / "seeds_improved.json").write_text(json.dumps({"name": "unet25d_ensemble"}))


def test_measures_match_the_published_seed0_numbers(results):
    m = seeds.measures(seeds.load("unet25d_test")["summary"])
    assert round(m["tumour_dice"], 3) == 0.616 and m["detected"] == 62
    assert [m[f"detected {b}"] for b in evaluate.BINS] == [16, 27, 19]
    assert round(m["fp_per_scan"], 1) == 1.3
    assert round(m["burden_error_mean_ml"], 1) == 17.9 and round(m["burden_error_median_ml"], 1) == 3.5
    m = seeds.measures(seeds.load("unet2d_test")["summary"])
    assert round(m["tumour_dice"], 3) == 0.621 and m["detected"] == 68


def test_summary_from_published_scans_is_unchanged(results):
    for name in ("unet2d_val", "unet2d_test", "unet25d_val", "unet25d_test"):
        data = seeds.load(name)
        assert json.dumps(evaluate.summarise(data["patients"])) == json.dumps(data["summary"])


def test_reproduction_check_accepts_identical_and_rejects_changed_scores(results):
    rows = seeds.load("unet25d_test")["patients"]
    seeds.check_reproduces("unet25d", "test", rows)
    changed = copy.deepcopy(rows)
    changed[0]["pred_ml"] += 0.001
    with pytest.raises(AssertionError):
        seeds.check_reproduces("unet25d", "test", changed)


def test_summary_leaves_published_files_unchanged_and_reports_every_run(results):
    add_runs(results)
    before = {p.name: p.read_bytes() for p in results.iterdir()}
    seeds.summary()
    assert before == {n: (results / n).read_bytes() for n in before}
    s = seeds.load("seeds_summary")
    dice = s["test"]["comparison"]["tumour_dice"]
    assert len(dice["unet2d"]) == len(dice["unet25d"]) == len(dice["difference_by_seed"]) == 3
    assert dice["mean_difference"] == pytest.approx(seeds.load("comparison_test")["tumour_dice"]["difference"])
    assert s["test"]["lesions"] == {"<1 ml": 42, "1-10 ml": 30, ">10 ml": 20}


def test_existing_results_are_never_overwritten(results):
    for name in PUBLISHED:
        with pytest.raises(AssertionError):
            seeds.write_new(name, {})


def test_test_set_needs_a_selection_and_is_scored_once(results):
    with pytest.raises(AssertionError):
        seeds.check_test_allowed("unet2d_s1")
    seeds.write_new("seeds_selection", {"unet2d_s1": {"min_ml": 0.1}})
    seeds.check_test_allowed("unet2d_s1")
    seeds.write_new("unet2d_s1_test", {})
    with pytest.raises(AssertionError):
        seeds.check_test_allowed("unet2d_s1")


def test_comparison_direction_and_overlap():
    def runs(a, b):
        return {r: {"x": v} for m, vs in zip(seeds.MODELS, (a, b)) for r, v in zip(seeds.RUNS[m], vs)}
    apart = seeds.compare(runs([1, 2, 3], [4, 5, 7]))["x"]
    assert apart["same_direction"] and not apart["models_overlap"]
    assert apart["difference_by_seed"] == [3, 3, 4] and apart["range_across_seeds"] == {"unet2d": 2, "unet25d": 3}
    mixed = seeds.compare(runs([1, 2, 3], [2, 2, 2]))["x"]
    assert not mixed["same_direction"] and mixed["models_overlap"]


def test_ensemble_averages_probabilities():
    torch.manual_seed(0)
    image = np.random.default_rng(0).integers(0, 256, (6, 32, 32), np.uint8)
    pairs = [(UNet(s, width=8).to(DEVICE).eval(), s) for s in (1, 5)]
    expected = sum(predict_probabilities(m, image, s).float() for m, s in pairs) / 2
    assert torch.allclose(seeds.average_probabilities(pairs, image), expected, atol=1e-6)
    one = seeds.average_probabilities(pairs[:1] * 3, image)
    assert torch.allclose(one, predict_probabilities(*pairs[0][:1], image, 1).float(), atol=1e-6)


def test_rotation_keeps_geometry_on_non_square_images():
    v = torch.zeros(1, 2, 60, 90)
    v[0, 0, 28:32, 65:69] = 1  # 22 pixels right of centre
    r = seeds.rotate(v, 90)[0]
    y, x = np.nonzero(r[0].numpy() > 0.5)
    assert abs(abs(y.mean() - 29.5) - 22) < 1 and abs(x.mean() - 44.5) < 1 and len(y) == 16
    assert r[1].max() == 0
    blob = torch.zeros(1, 1, 60, 90)
    blob[..., 20:40, 50:75] = 1
    back = seeds.rotate(seeds.rotate(blob, 10), -10)
    assert ((back > 0.5) == (blob > 0.5)).float().mean() > 0.99


def test_rotated_views_are_turned_back():
    class Threshold(torch.nn.Module):  # labels bright pixels as tumour
        def forward(self, x):
            return torch.cat([-20 * x, torch.full_like(x, -20), 20 * x], 1)
    image = np.zeros((2, 64, 96), np.uint8)
    image[:, 20:40, 60:80] = 255
    p = seeds.average_probabilities([(Threshold(), 1)], image, seeds.ANGLES)
    assert torch.allclose(p.sum(0), torch.ones(2, 64, 96), atol=5e-3)
    assert ((p.argmax(0).numpy() == 2) == (image > 0)).mean() > 0.98


def test_improvement_candidates():
    assert len(seeds.CANDIDATES) == 6 and list(seeds.CANDIDATES)[:2] == list(seeds.ENSEMBLES)
    assert seeds.CANDIDATES["all_ensemble_tta"] == (("unet2d", "unet25d"), True)
