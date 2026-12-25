import math

import numpy as np
import pytest

from ctliver.metrics import dice, lesion_table, surface_dice, surface_faces, volume_ml

SP = (2.0, 1.0, 1.0)


def box(*boxes, shape=(20, 40, 40)):
    m = np.zeros(shape, bool)
    for z, y, x, n in boxes:
        m[z:z + n, y:y + n, x:x + n] = True
    return m


def test_dice_identical_disjoint_half():
    a, b = box((2, 2, 2, 4)), box((12, 20, 20, 4))
    assert dice(a, a) == 1
    assert dice(a, b) == 0
    half = a.copy()
    half[2:4] = False
    assert dice(half, a) == pytest.approx(2 * 32 / (32 + 64))


def test_dice_empty_is_undefined_not_perfect():
    e, a = box(), box((2, 2, 2, 4))
    assert math.isnan(dice(e, e))
    assert dice(a, e) == 0


def test_volume_uses_spacing():
    assert volume_ml(box((0, 0, 0, 10)), SP) == pytest.approx(2.0)


def test_ground_truth_against_itself():
    gt = box((2, 2, 2, 4), (10, 20, 20, 6))
    lesions, fps = lesion_table(gt, gt, SP)
    assert len(lesions) == 2 and fps == []
    assert all(l["dice"] == 1 and l["detected"] and l["overlap"] for l in lesions)
    assert sorted(l["volume_ml"] for l in lesions) == pytest.approx([0.128, 0.432])


def test_missed_lesion_and_false_positive():
    gt = box((2, 2, 2, 4), (10, 20, 20, 6))
    pred = box((10, 20, 20, 6), (2, 30, 30, 3))
    lesions, fps = lesion_table(pred, gt, SP)
    assert sorted(l["detected"] for l in lesions) == [False, True]
    assert fps == pytest.approx([0.054])


def test_merged_prediction_is_shared_between_lesions():
    gt = box((5, 5, 5, 4), (5, 5, 11, 4))
    pred = np.zeros_like(gt)
    pred[5:9, 5:9, 5:15] = True  # one blob bridging both lesions
    lesions, fps = lesion_table(pred, gt, SP)
    assert fps == []
    # each lesion: 64 true voxels, plus one 16-voxel bridge plane
    assert [l["dice"] for l in lesions] == pytest.approx([2 * 64 / (64 + 80)] * 2)


def test_diagonal_voxels_are_one_lesion():
    gt = np.zeros((4, 4, 4), bool)
    gt[1, 1, 1] = gt[2, 2, 2] = True
    assert len(lesion_table(gt, gt, SP)[0]) == 1


def test_empty_cases():
    e, a = box(), box((2, 2, 2, 4))
    assert lesion_table(e, e, SP) == ([], [])
    assert len(lesion_table(a, e, SP)[1]) == 1
    lesions, fps = lesion_table(e, a, SP)
    assert not lesions[0]["detected"] and lesions[0]["dice"] == 0 and fps == []


def test_surface_area_uses_spacing():
    _, area = surface_faces(box((2, 2, 2, 4)), SP)  # 8 x 4 x 4 mm
    assert area.sum() == pytest.approx(2 * 4 * 4 + 4 * 8 * 4)


def test_surface_dice_identical_disjoint_empty():
    a, b, e = box((2, 2, 2, 4)), box((12, 20, 20, 4)), box()
    assert surface_dice(a, a, SP, 0) == 1
    assert surface_dice(a, b, SP, 2.5) == 0
    assert surface_dice(a, e, SP, 2.5) == surface_dice(e, a, SP, 2.5) == 0
    assert math.isnan(surface_dice(e, e, SP, 2.5))


def test_surface_dice_measures_shift_in_mm():
    a = box((4, 10, 10, 10))
    z1, y2, y3 = box((5, 10, 10, 10)), box((4, 12, 10, 10)), box((4, 13, 10, 10))
    assert surface_dice(a, z1, SP, 2.0) == 1  # one 2 mm slice
    assert surface_dice(a, z1, SP, 1.9) < 1
    assert surface_dice(a, y2, SP, 2.5) == 1
    assert surface_dice(a, y3, SP, 2.5) < 1
    assert surface_dice(a, y3, SP, 2.5) == surface_dice(y3, a, SP, 2.5)


def test_surface_dice_of_slabs_by_hand():
    a, b = np.zeros((20, 40, 40), bool), np.zeros((20, 40, 40), bool)
    a[:, :, :10] = b[:, :, :20] = True  # share one face; the opposite faces are 10 mm apart
    sp = (1.0, 1.0, 1.0)
    # x faces: one of two agrees per mask. y and z faces of b more than 2 mm beyond a do not.
    side = 2 * (40 + 20)  # perimeter in y and z
    total = 4 * 20 * 40 + side * (10 + 20)
    # b: faces centred at x = 0..11 are within 2 mm of a's last side face (x = 9)
    # its far x face is 10 mm away; a's far x face (x = 9.5) is inside b, near only at the rim
    rim = 20 * 40 - 16 * 36  # centres within 2 mm of b's side surface: 0.5 and 1.5 mm, two deep
    assert surface_dice(a, b, sp, 2.0) == pytest.approx((2 * 20 * 40 + rim + side * (10 + 12)) / total)


def test_surface_dice_does_not_depend_on_position():
    a, b = box((4, 10, 10, 8)), box((5, 11, 9, 8))
    assert surface_dice(a, b, SP, 1.0) == surface_dice(np.roll(a, 9, 2), np.roll(b, 9, 2), SP, 1.0)
