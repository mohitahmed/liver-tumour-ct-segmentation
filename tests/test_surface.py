import numpy as np
import pytest

from ctliver.surface import foreground, summarise


def test_foreground_covers_both_volumes():
    a, b = np.zeros((10, 12, 14), np.uint8), np.zeros((10, 12, 14), np.uint8)
    a[2, 3, 4], b[7, 8, 9] = 1, 2
    assert foreground(a, b) == np.s_[2:8, 3:9, 4:10]


def test_summary_leaves_out_scans_without_tumour():
    rows = [dict(liver=1.0, tumour=0.5), dict(liver=0.8, tumour=float("nan")), dict(liver=0.9, tumour=0.0)]
    s = summarise(rows)
    assert s["tumour"]["n"] == 2 and s["tumour"]["mean"] == pytest.approx(0.25)
    assert s["liver"]["n"] == 3 and s["liver"]["mean"] == pytest.approx(0.9)


def test_3d_picture_uses_the_scoring_rules():
    outcomes = pytest.importorskip("ctliver.render").outcomes
    gt, pred = np.ones((20, 40, 40), np.uint8), np.ones((20, 40, 40), np.uint8)
    gt[2:6, 2:6, 2:6] = pred[2:6, 2:6, 2:6] = 2  # found
    gt[2:6, 20:26, 20:26] = 2  # missed
    pred[14:16, 30:33, 30:33] = 2  # false alarm
    (found, missed, false), counts = outcomes(pred, gt, (1.0, 1.0, 1.0))
    assert counts == (1, 1, 1)
    assert [int(m.sum()) for m in (found, missed, false)] == [64, 144, 18]
