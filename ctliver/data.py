"""Patient split, preprocessing cache and patch sampling.

Run `python -m ctliver.data` once to build the split and the cache.
"""
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

RAW = Path("data/raw/Task03_Liver")
CACHE = Path("data/cache")
SPLIT = Path("splits/split_seed0.json")
REPEATS = Path("splits/suspected_repeat_scans.json")  # see scripts/find_repeat_scans.py
HU_RANGE = (-100, 400)
SPACING = (2.5, 1.0, 1.0)  # working grid, mm, (z, y, x)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_nifti(path):
    """Return array as (z, y, x) in RAS orientation, and its spacing in the same order."""
    img = nib.as_closest_canonical(nib.load(path))
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3][::-1])
    return np.asarray(img.dataobj).transpose(2, 1, 0), spacing


def load_case(case):
    image, spacing = load_nifti(RAW / "imagesTr" / f"{case}.nii.gz")
    label, label_spacing = load_nifti(RAW / "labelsTr" / f"{case}.nii.gz")
    assert image.shape == label.shape, case
    assert np.allclose(spacing, label_spacing, atol=1e-3), case
    assert label.min() >= 0 and label.max() <= 2, case
    return image, label.astype(np.uint8), spacing


def make_split(has_tumour, seed, n_val=15, n_test=16, train_only=()):
    """Split of scans, stratified on whether the scan has any tumour.

    `train_only` lists suspected repeat scans of one patient; they never reach val or test.
    """
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    free_fraction = sum(not t for t in has_tumour.values()) / len(has_tumour)
    eligible = {c: t for c, t in has_tumour.items() if c not in set(train_only)}
    free = sorted(c for c, t in eligible.items() if not t)
    bearing = sorted(c for c, t in eligible.items() if t)
    rng.shuffle(free)
    rng.shuffle(bearing)
    for name, size in (("val", n_val), ("test", n_test)):
        k = round(size * free_fraction)
        split[name] = [free.pop() for _ in range(k)] + [bearing.pop() for _ in range(size - k)]
    split["train"] = free + bearing + list(train_only)
    return {k: sorted(v, key=lambda c: int(c.split("_")[1])) for k, v in split.items()}


def normalise(hu):
    """Window to HU_RANGE and store as uint8 (about 2 HU per level, well below CT noise)."""
    lo, hi = HU_RANGE
    out = np.empty(hu.shape, np.uint8)
    for i in range(len(hu)):  # slice by slice: the largest scans exceed 250 million voxels
        out[i] = np.round((np.clip(hu[i].astype(np.float32), lo, hi) - lo) / (hi - lo) * 255)
    return out


def resample(vol, shape):
    """Separable linear resampling of a (z, y, x) float tensor, anti-aliased when shrinking."""
    def linear(x, size):
        return F.interpolate(x[:, None], size=size, mode="bilinear", align_corners=False,
                             antialias=True)[:, 0]
    vol = linear(vol, tuple(shape[1:]))
    return linear(vol.permute(1, 2, 0), (shape[2], shape[0])).permute(2, 0, 1)


def argmax_resampled(channels, shape):
    """Resample class maps one at a time and take the argmax, keeping memory bounded."""
    best = label = None
    for c, channel in enumerate(channels):
        r = resample(channel.to(DEVICE).float(), shape)
        if best is None:
            best, label = r, torch.zeros(tuple(shape), dtype=torch.uint8, device=DEVICE)
        else:
            label.masked_fill_(r > best, c)
            torch.maximum(best, r, out=best)
        del r
    return label.cpu().numpy()


def resample_labels(label, shape):
    t = torch.from_numpy(label)
    return argmax_resampled((t == c for c in range(3)), shape)


def working_shape(shape, spacing):
    return tuple(max(1, round(n * s / t)) for n, s, t in zip(shape, spacing, SPACING))


def crop(image, label, z, cy, cx, size, slices):
    """Square patch centred at (cy, cx): `slices` adjacent slices and the centre label."""
    half = slices // 2
    zs = np.clip(np.arange(z - half, z + half + 1), 0, len(image) - 1)
    x = np.zeros((slices, size, size), np.uint8)
    y = np.zeros((size, size), np.uint8)
    top, left = cy - size // 2, cx - size // 2
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + size, image.shape[1]), min(left + size, image.shape[2])
    dst = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
    for i, zi in enumerate(zs):
        x[i][dst] = image[zi, y0:y1, x0:x1]
    y[dst] = label[z, y0:y1, x0:x1]
    return x, y


class Patches(torch.utils.data.Dataset):
    """Patch number `i` depends only on (seed, i), so training resumes exactly where it stopped.

    Half of patches are centred on tumour, a quarter on liver, a quarter anywhere. The patient is
    drawn first, so patients with huge tumours do not dominate.
    """

    def __init__(self, cases, slices, length, seed=0, size=256):
        self.cases, self.slices, self.length, self.seed, self.size = cases, slices, length, seed, size
        meta = json.loads((CACHE / "meta.json").read_text())
        self.index = {c: meta[c]["slices_with"] for c in cases}
        self.tumour_cases = [c for c in cases if self.index[c]["tumour"]]
        self.arrays = {}

    def __len__(self):
        return self.length

    def open(self, case):
        if case not in self.arrays:
            self.arrays[case] = [np.load(CACHE / f"{case}_{k}.npy", mmap_mode="r")
                                 for k in ("image", "label")]
        return self.arrays[case]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        kind = rng.choice(["tumour", "liver", "any"], p=[0.5, 0.25, 0.25])
        case = rng.choice(self.tumour_cases if kind == "tumour" else self.cases)
        image, label = self.open(case)
        if kind == "any":
            z, cy, cx = (int(rng.integers(n)) for n in image.shape)
        else:
            z = int(rng.choice(self.index[case][kind]))
            points = np.argwhere(label[z] == 2 if kind == "tumour" else label[z] >= 1)
            jitter = rng.integers(-self.size // 4, self.size // 4 + 1, 2)
            cy, cx = (int(v) for v in points[rng.integers(len(points))] + jitter)
        x, y = crop(image, label, z, cy, cx, self.size, self.slices)
        return torch.from_numpy(x), torch.from_numpy(y)


def build_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    cases = sorted((p.name.removesuffix(".nii.gz") for p in (RAW / "labelsTr").glob("liver_*.nii.gz")),
                   key=lambda c: int(c.split("_")[1]))
    assert len(cases) == 131, len(cases)
    meta_path = CACHE / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for case in tqdm(cases):
        if case in meta:
            continue
        image, label, spacing = load_case(case)
        shape = working_shape(image.shape, spacing)
        small = resample(torch.from_numpy(normalise(image)).to(DEVICE).float(), shape)
        small_label = resample_labels(label, shape)
        np.save(CACHE / f"{case}_image.npy", small.round().clamp(0, 255).byte().cpu().numpy())
        np.save(CACHE / f"{case}_label.npy", small_label)
        meta[case] = dict(
            shape=image.shape, spacing=spacing,
            voxels={"total": label.size, "liver": int((label >= 1).sum()), "tumour": int((label == 2).sum())},
            slices_with={"liver": np.flatnonzero((small_label >= 1).any((1, 2))).tolist(),
                         "tumour": np.flatnonzero((small_label == 2).any((1, 2))).tolist()})
        meta_path.write_text(json.dumps(meta))
    if not SPLIT.exists():
        repeats = [c for group in json.loads(REPEATS.read_text()) for c in group]
        split = make_split({c: meta[c]["voxels"]["tumour"] > 0 for c in cases}, seed=0, train_only=repeats)
        SPLIT.write_text(json.dumps(split, indent=1))


def load_split():
    return json.loads(SPLIT.read_text())


if __name__ == "__main__":
    build_cache()
