import numpy as np
import torch

from ctliver.data import crop, make_split, normalise, resample, resample_labels


def test_split_is_disjoint_complete_and_reproducible():
    has = {f"liver_{i}": i % 10 != 0 for i in range(131)}
    s = make_split(has, seed=0)
    assert [len(s[k]) for k in ("train", "val", "test")] == [100, 15, 16]
    assert set(s["train"]) | set(s["val"]) | set(s["test"]) == set(has)
    assert s == make_split(has, seed=0) != make_split(has, seed=1)
    # 14 of 131 are tumour-free, so 15 and 16 scans should hold 2 each
    assert [sum(not has[c] for c in s[k]) for k in ("val", "test")] == [2, 2]


def test_suspected_repeat_scans_only_go_to_train():
    has = {f"liver_{i}": i % 10 != 0 for i in range(131)}
    repeats = [f"liver_{i}" for i in range(40)]
    for seed in range(5):
        s = make_split(has, seed, train_only=repeats)
        assert set(repeats) <= set(s["train"])
        assert [len(s[k]) for k in ("train", "val", "test")] == [100, 15, 16]


def test_normalise_clips_hu():
    out = normalise(np.array([-1000, -100, 150, 400, 3000]))
    assert out.dtype == np.uint8 and out.tolist() == [0, 0, 128, 255, 255]


def test_resample_keeps_orientation_and_constant():
    v = torch.zeros(10, 20, 30)
    v[7:, :5, 20:] = 1
    r = resample(v, (5, 10, 15))
    assert r.shape == (5, 10, 15)
    assert r[4, 0, 14] > 0.9 and r[0, 9, 0] < 0.1
    assert torch.allclose(resample(torch.ones(4, 6, 8), (9, 5, 16)), torch.ones(9, 5, 16))


def test_label_round_trip():
    lab = np.zeros((20, 40, 40), np.uint8)
    lab[4:16, 8:32, 8:32] = 1
    lab[8:12, 16:24, 16:24] = 2
    back = resample_labels(resample_labels(lab, (10, 20, 20)), lab.shape)
    assert back.dtype == np.uint8 and (back == lab).mean() > 0.98 and set(np.unique(back)) == {0, 1, 2}


def test_crop_pads_at_borders_with_neighbouring_slices():
    img = np.arange(4, dtype=np.uint8)[:, None, None] * np.ones((4, 30, 30), np.uint8)
    lab = np.ones((4, 30, 30), np.uint8)
    x, y = crop(img, lab, z=0, cy=0, cx=0, size=16, slices=5)
    assert x.shape == (5, 16, 16) and y.shape == (16, 16)
    assert x[:, 15, 15].tolist() == [0, 0, 0, 1, 2]  # edge slices repeat
    assert y[0, 0] == 0 and y[15, 15] == 1
