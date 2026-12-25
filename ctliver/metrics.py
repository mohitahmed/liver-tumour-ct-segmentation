"""Per-patient and per-lesion segmentation metrics. Arrays are (z, y, x), spacing in mm."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

CONN = np.ones((3, 3, 3))  # 26-connectivity
DETECTION_DICE = 0.1


def dice(pred, gt):
    """Dice of two boolean masks. Undefined (NaN) when both are empty."""
    total = np.count_nonzero(pred) + np.count_nonzero(gt)
    return 2 * np.count_nonzero(pred & gt) / total if total else float("nan")


def volume_ml(mask, spacing):
    return float(np.count_nonzero(mask) * np.prod(spacing) / 1000)


def surface_faces(mask, spacing):
    """Centres (mm) and areas (mm2) of the voxel faces between inside and outside the mask."""
    padded = np.pad(mask, 1)
    centres, areas = [], []
    for axis in range(3):
        faces = np.argwhere(np.diff(padded, axis=axis)) - 1.0  # face k lies between voxels k and k + 1
        faces[:, axis] += 0.5
        centres.append(faces * spacing)
        areas.append(np.full(len(faces), np.prod(spacing) / spacing[axis]))
    return np.concatenate(centres), np.concatenate(areas)


def surface_dice(pred, gt, spacing, tolerance):
    """Normalised surface Dice: share of both surfaces within `tolerance` mm of the other one.

    Undefined (NaN) when both masks are empty, and 0 when only one is.
    """
    occupied = pred | gt
    if not occupied.any():
        return float("nan")
    if not (pred.any() and gt.any()):
        return 0.0
    box = ndimage.find_objects(occupied.astype(np.uint8))[0]
    (a, area_a), (b, area_b) = (surface_faces(m[box], spacing) for m in (pred, gt))
    limit = tolerance + 1e-6
    near_a = np.isfinite(cKDTree(b).query(a, distance_upper_bound=limit, workers=-1)[0])
    near_b = np.isfinite(cKDTree(a).query(b, distance_upper_bound=limit, workers=-1)[0])
    return float((area_a[near_a].sum() + area_b[near_b].sum()) / (area_a.sum() + area_b.sum()))


def lesion_table(pred, gt, spacing):
    """Score every true lesion and list false-positive lesion volumes (ml).

    Predicted components touching a true lesion have each voxel assigned to the nearest true
    lesion. Without this, one blob covering a large and a small lesion would score close to
    zero on the small one even if it covered it perfectly.
    """
    occupied = pred | gt
    if not occupied.any():
        return [], []
    box = ndimage.find_objects(occupied.astype(np.uint8))[0]
    pred, gt = pred[box], gt[box]
    voxel_ml = float(np.prod(spacing) / 1000)

    gt_lab, n_gt = ndimage.label(gt, CONN)
    pr_lab, n_pr = ndimage.label(pred, CONN)
    pr_size = np.bincount(pr_lab.ravel(), minlength=n_pr + 1)
    touching = np.zeros(n_pr + 1, bool)
    touching[pr_lab[gt]] = True
    touching[0] = False
    fps = [float(pr_size[i] * voxel_ml) for i in range(1, n_pr + 1) if not touching[i]]

    size = np.bincount(gt_lab.ravel(), minlength=n_gt + 1)
    inter = np.bincount(gt_lab[pred], minlength=n_gt + 1)
    assigned = inter.copy()
    outside = np.argwhere(touching[pr_lab] & ~gt)
    if len(outside):
        surface = np.argwhere(gt & ~ndimage.binary_erosion(gt))
        _, nearest = cKDTree(surface * spacing).query(outside * spacing, workers=-1)
        assigned += np.bincount(gt_lab[tuple(surface[nearest].T)], minlength=n_gt + 1)

    lesions = []
    for i in range(1, n_gt + 1):
        d = float(2 * inter[i] / (size[i] + assigned[i]))
        lesions.append(dict(volume_ml=float(size[i] * voxel_ml), voxels=int(size[i]), dice=d,
                            overlap=bool(inter[i]), detected=d > DETECTION_DICE))
    return lesions, fps
