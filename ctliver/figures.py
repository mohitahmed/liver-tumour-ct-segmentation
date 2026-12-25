"""Draw the README figures from results/ and saved predictions: python -m ctliver.figures"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import HU_RANGE, load_case
from .evaluate import CEILING, SELECTION, pred_path, remove_small

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LABEL = {"unet2d": "2D (1 slice)", "unet25d": "2.5D (5 slices)"}
COLOUR = {"unet2d": BLUE, "unet25d": ORANGE}
FIGURES = Path("figures")

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "axes.titlelocation": "left",
    "axes.titlesize": 11})


def load(name, split):
    return json.loads(Path(f"results/{name}_{split}.json").read_text())


def save(fig, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() != "linear":  # 1, 10, 100 rather than powers of ten
                axis.set_major_formatter("{x:g}")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def training_curves(names):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, key, title in zip(axes, ("loss", "liver", "tumour"),
                              ("Training loss", "Validation liver Dice", "Validation tumour Dice")):
        for n in names:
            h = json.loads(Path(f"results/{n}_history.json").read_text())
            ax.plot([r["step"] / 1000 for r in h], [r[key] for r in h], color=COLOUR[n], lw=2, label=LABEL[n])
            best = max(h, key=lambda r: (r["liver"] + r["tumour"]) / 2)
            ax.plot(best["step"] / 1000, best[key], "o", ms=8, color=COLOUR[n], mec="white", mew=1.5)
        ax.set(title=title, xlabel="Iterations (thousands)")
    axes[0].legend()
    save(fig, "training_curves")


def lesion_size(name):
    """Dice against volume per lesion, with the ceiling set by the working grid."""
    data = load(name, "test")
    lesions = [l for p in data["patients"] for l in p["lesions"]]
    ceiling = [l for p in load(CEILING, "test")["patients"] for l in p["lesions"]]
    v = np.array([l["volume_ml"] for l in lesions])
    assert np.array_equal(v, [l["volume_ml"] for l in ceiling])
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    ax.scatter(v, [l["dice"] for l in ceiling], s=26, facecolors="none", edgecolors=MUTED, lw=0.8,
               label="Best possible on the working grid")
    ax.scatter(v, [l["dice"] for l in lesions], s=42, color=BLUE, edgecolors="white", lw=0.8,
               label=LABEL[name], zorder=3)
    for x in (1, 10):
        ax.axvline(x, color=MUTED, lw=1, ls=(0, (4, 3)))
    lo, hi = v.min() * 0.7, max(v.max(), 10) * 1.4
    for (key, b), a, z in zip(data["summary"]["bins"].items(), (lo, 1, 10), (1, 10, hi)):
        ax.text(np.sqrt(a * z), 1.07, f"{key}\n{b['detected']} of {b['n']} found", ha="center", va="bottom")
    ax.set(xscale="log", xlim=(lo, hi), ylim=(-0.04, 1.05),
           xlabel="True lesion volume (ml, log scale)", ylabel="Lesion Dice")
    fig.legend(loc="outside lower center", ncols=2)
    save(fig, "dice_vs_lesion_volume")


def burden(name):
    data = load(name, "test")
    t = np.array([p["true_ml"] for p in data["patients"]])
    p = np.array([p["pred_ml"] for p in data["patients"]])
    b = data["summary"]["burden"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    top = max(t.max(), p.max()) * 1.5
    a1.plot([0, top], [0, top], color=MUTED, lw=1, ls=(0, (4, 3)))
    a1.scatter(t, p, s=48, color=BLUE, edgecolors="white", zorder=3)
    a1.set_xscale("symlog", linthresh=1)
    a1.set_yscale("symlog", linthresh=1)
    a1.set(xlim=(-0.3, top), ylim=(-0.3, top), xlabel="True tumour burden (ml)",
           ylabel="Predicted tumour burden (ml)", title="Predicted against true (dashed: perfect)")
    a2.scatter((t + p) / 2, p - t, s=48, color=BLUE, edgecolors="white", zorder=3)
    for y, text in ((b["bias_ml"], "mean"), (b["limits_ml"][0], "-1.96 SD"), (b["limits_ml"][1], "+1.96 SD")):
        a2.axhline(y, color=MUTED, lw=1, ls="-" if text == "mean" else (0, (4, 3)))
        a2.annotate(f"{text} {y:+.1f}", (1.01, y), xycoords=("axes fraction", "data"), va="center",
                    color=MUTED, fontsize=9)
    a2.set_xscale("symlog", linthresh=1)
    a2.set(xlim=(-0.3, top), xlabel="Mean of true and predicted (ml)", ylabel="Predicted minus true (ml)",
           title="Bland-Altman")
    save(fig, "tumour_burden")


def cases(name):
    """Best and worst tumour-bearing test patients, on the slice with most true tumour."""
    data = load(name, "test")
    ranked = sorted((p for p in data["patients"] if p["has_tumour"]), key=lambda p: p["tumour_dice"])
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    for row, (title, p) in zip(axes, (("Best", ranked[-1]), ("Worst", ranked[0]))):
        image, gt, spacing = load_case(p["case"])
        pred = remove_small(np.load(pred_path(name, p["case"]))["pred"], spacing, data["min_ml"])
        z = int((gt == 2).sum((1, 2)).argmax())
        ys, xs = np.nonzero((gt[z] > 0) | (pred[z] > 0))
        box = np.s_[max(ys.min() - 30, 0):ys.max() + 30, max(xs.min() - 30, 0):xs.max() + 30]
        for ax, mask, head in zip(row, (None, gt, pred), ("CT", "Ground truth", "Prediction")):
            # arrays are in RAS order; flipping both axes gives the usual radiological view
            def view(a):
                return a[z][box][::-1, ::-1]
            ax.imshow(view(image), cmap="gray", vmin=HU_RANGE[0], vmax=HU_RANGE[1], aspect=spacing[1] / spacing[2])
            if mask is not None:
                m = view(mask)
                for region, colour in ((m >= 1, AQUA), (m == 2, ORANGE)):
                    if region.any():
                        ax.contour(region, [0.5], colors=colour, linewidths=1.5)
            ax.set(title=head, xticks=[], yticks=[])
            ax.grid(False)
            ax.spines[:].set_visible(False)
        row[0].set_ylabel(f"{title}: tumour Dice {p['tumour_dice']:.2f}")
    fig.legend(handles=[plt.Line2D([], [], color=AQUA, label="Liver"),
                        plt.Line2D([], [], color=ORANGE, label="Tumour")], loc="outside lower center", ncols=2)
    save(fig, "best_worst_cases")


def seed_runs():
    """One dot per training run; lines join the two models trained with the same seed."""
    s = json.loads(Path("results/seeds_summary.json").read_text())["test"]
    names = list(LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    n_small = s["lesions"]["<1 ml"]
    for ax, key, title, limits in zip(axes, ("tumour_dice", "detected <1 ml"),
                                      ("Mean tumour Dice", f"Lesions under 1 ml detected (of {n_small})"),
                                      ((0.5, 0.75), (0, n_small))):
        runs = [s["comparison"][key][n] for n in names]
        for pair in zip(*runs):
            ax.plot((0, 1), pair, color=MUTED, lw=1, alpha=0.6, zorder=1)
        for x, n in enumerate(names):
            ax.scatter([x] * len(runs[x]), runs[x], s=64, color=COLOUR[n], edgecolors="white", lw=1, zorder=3)
        ax.set(title=title, xlim=(-0.4, 1.5), ylim=limits, xticks=(0, 1), xticklabels=[LABEL[n] for n in names])
        y = -np.inf
        for value, seed in sorted((v, k) for k, v in enumerate(runs[1])):  # spread labels that would touch
            y = max(value, y + 0.055 * (limits[1] - limits[0]))
            ax.annotate(f"seed {seed}", (1, y), xytext=(10, 0), textcoords="offset points", va="center",
                        color=MUTED, fontsize=9)
        ax.grid(False, axis="x")
    save(fig, "seed_runs")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    chosen = json.loads(SELECTION.read_text())
    training_curves(list(chosen["models"]))
    for draw in (lesion_size, burden, cases):
        draw(chosen["preferred"])
    if Path("results/seeds_summary.json").exists():
        seed_runs()
