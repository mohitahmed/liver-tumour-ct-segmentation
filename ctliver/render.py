"""3D picture of one test scan: python -m ctliver.render

The liver is see-through. True lesions are coloured by whether the headline model found them, and
predicted regions that touch no true lesion are shown as false alarms.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
from scipy import ndimage

from .data import RAW, load_nifti
from .evaluate import SELECTION, pred_path, remove_small
from .figures import FIGURES, INK
from .metrics import CONN, lesion_table
from .surface import foreground

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASE = "liver_109"  # shows all three outcomes, and its tumour Dice is close to the median
LIVER = "#d9a08f"
FOUND, MISSED, FALSE = "#257de0", "#d7263d", "#f5b700"


def outcomes(pred, gt, spacing):
    """Masks of found lesions, missed lesions and false alarms, by the rules used for scoring."""
    lesions, fps = lesion_table(pred == 2, gt == 2, spacing)
    true, _ = ndimage.label(gt == 2, CONN)  # numbered in the same order as `lesions`
    found = np.array([False] + [l["detected"] for l in lesions])
    regions, n = ndimage.label(pred == 2, CONN)
    touching = np.zeros(n + 1, bool)
    touching[np.unique(regions[gt == 2])] = True
    touching[0] = True
    masks = found[true], (true > 0) & ~found[true], ~touching[regions]
    counts = int(found.sum()), len(lesions) - int(found.sum()), int((~touching).sum())
    assert counts[2] == len(fps)
    return masks, counts


def mesh(mask, spacing, smooth):
    """Smoothed surface in mm, with x to the patient's right, y to the front, z to the head (from RAS)."""
    volume = np.pad(mask, 2).astype(np.float32).transpose(2, 1, 0)
    grid = pv.ImageData(dimensions=volume.shape, spacing=spacing[::-1])
    grid["mask"] = volume.ravel(order="F")
    surface = grid.contour([0.5], scalars="mask")
    return surface.smooth_taubin(n_iter=smooth, pass_band=0.05).compute_normals(split_vertices=False)


def draw(case=CASE):
    name = json.loads(SELECTION.read_text())["preferred"]
    data = json.loads(Path(f"results/{name}_test.json").read_text())
    row = next(p for p in data["patients"] if p["case"] == case)
    gt, spacing = load_nifti(RAW / "labelsTr" / f"{case}.nii.gz")
    gt = gt.astype(np.uint8)
    pred = remove_small(np.load(pred_path(name, case))["pred"], spacing, data["min_ml"])
    box = foreground(pred, gt)
    masks, counts = outcomes(pred[box], gt[box], spacing)
    detected = sum(l["detected"] for l in row["lesions"])
    assert counts == (detected, len(row["lesions"]) - detected, len(row["fp_ml"])), "differs from the published scores"

    plot = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(2400, 1050), border=False)
    liver = mesh(gt[box] >= 1, spacing, 60)
    parts = [(mesh(m, spacing, 20), c) for m, c in zip(masks, (FOUND, MISSED, FALSE)) if m.any()]
    # viewer in front of the patient, then from below: the patient's right is on the left in both, as in CT
    for i, (direction, up) in enumerate((((0, 1, 0), (0, 0, 1)), ((0, 0, -1), (0, 1, 0)))):
        plot.subplot(0, i)
        plot.set_background("white")
        plot.add_mesh(liver, color=LIVER, opacity=0.22, smooth_shading=True, specular=0.2)
        for surface, colour in parts:
            plot.add_mesh(surface, color=colour, smooth_shading=True, specular=0.3)
        plot.enable_depth_peeling(12)
        plot.enable_parallel_projection()
        centre = np.array(liver.center)
        plot.camera_position = [centre + 600 * np.array(direction), centre, up]
        plot.reset_camera(bounds=liver.bounds)
        plot.camera.zoom(1.35)
    plot.enable_anti_aliasing("ssaa")
    image = plot.screenshot(return_img=True)
    plot.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    half = image.shape[1] // 2
    rows = np.flatnonzero((image < 250).any((1, 2)))
    image = image[max(rows[0] - 20, 0):rows[-1] + 20]
    for ax, part, title in zip(axes, (image[:, :half], image[:, half:]), ("From the front", "From below")):
        ax.imshow(part)
        ax.set_title(title)
        ax.axis("off")
    labels = [f"{t} ({n})" for t, n in zip(("Found", "Missed", "False alarm"), counts)]
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=10, color=c, label=t)
                        for c, t in zip((FOUND, MISSED, FALSE, LIVER), (*labels, "Liver"))],
               loc="outside lower center", ncols=4, labelcolor=INK)
    fig.savefig(FIGURES / "lesions_3d.png")
    plt.close(fig)


if __name__ == "__main__":
    draw()
