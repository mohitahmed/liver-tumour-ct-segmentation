import math

import numpy as np
import pytest

from ctliver.evaluate import remove_small, score_case, summarise


def case(tumours=(), liver=True):
    m = np.zeros((20, 40, 40), np.uint8)
    if liver:
        m[1:19, 2:38, 2:38] = 1
    for z, y, x, n in tumours:
        m[z:z + n, y:y + n, x:x + n] = 2
    return m


SP = (1.0, 1.0, 1.0)


def test_remove_small_turns_specks_into_liver():
    out = remove_small(case([(2, 5, 5, 2), (8, 20, 20, 6)]), SP, 0.1)
    assert (out == 2).sum() == 216
    assert out[2, 5, 5] == 1


def test_perfect_prediction_summary():
    gt = case([(8, 20, 20, 6), (2, 5, 5, 11)])
    s = summarise([score_case("a", gt, gt, SP), score_case("b", gt, gt, SP)])
    assert s["liver_dice"]["mean"] == s["tumour_dice"]["mean"] == 1
    assert s["sensitivity"]["mean"] == 1 and s["fp_per_patient"]["mean"] == 0
    assert s["burden"]["mae_ml"] == 0
    assert s["bins"]["<1 ml"]["n"] == 2 and s["bins"]["1-10 ml"]["n"] == 2
    assert s["bins"][">10 ml"]["n"] == 0


def test_tumour_free_patient_does_not_inflate_tumour_dice():
    with_t, free = case([(8, 20, 20, 6)]), case()
    rows = [score_case("a", free, with_t, SP), score_case("b", free, free, SP)]
    assert math.isnan(rows[1]["tumour_dice"])
    s = summarise(rows)
    assert s["tumour_dice"]["mean"] == 0 and s["tumour_dice"]["n"] == 1


def test_false_alarm_in_tumour_free_patient_is_reported():
    s = summarise([score_case("a", case([(8, 20, 20, 10)]), case(), SP),
                   score_case("b", case([(8, 20, 20, 6)]), case([(8, 20, 20, 6)]), SP)])
    assert s["fp_per_patient"]["mean"] == 0.5
    assert s["tumour_free"] == {"patients": 1, "with_false_alarm": 1, "false_volume_ml": [1.0]}
    assert s["burden"]["bias_ml"] == pytest.approx(0.5)
