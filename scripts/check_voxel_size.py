"""Find scans whose stored voxel size is a placeholder: python -m scripts.check_voxel_size

Twenty scans claim voxels of exactly 1 x 1 x 1 mm. Liver height, which depends on the slice spacing, shows
whether that is believable. Needs the cache; writes results/voxel_size_check.json.
"""
import json
from pathlib import Path

import numpy as np

from ctliver.data import CACHE, SPACING, load_split
from ctliver.evaluate import BINS

meta = json.loads((CACHE / "meta.json").read_text())
height = {c: (max(m["slices_with"]["liver"]) - min(m["slices_with"]["liver"]) + 1) * SPACING[0] for c, m in meta.items()}
unit = [c for c, m in meta.items() if np.allclose(m["spacing"], 1)]
rest = [c for c in meta if c not in unit]
out = dict(scans=unit, split={k: [c for c in v if c in unit] for k, v in load_split().items()},
           liver_height_mm={"placeholder": {c: height[c] for c in unit},
                            "others": dict(n=len(rest), min=min(height[c] for c in rest),
                                           median=float(np.median([height[c] for c in rest])))},
           shorter_than_every_other_scan=sum(height[c] < min(height[r] for r in rest) for c in unit))
patients = json.loads(Path("results/unet25d_test.json").read_text())["patients"]
for group, keep in (("placeholder", True), ("others", False)):
    rows = [p for p in patients if (p["case"] in unit) == keep]
    lesions = [l for p in rows for l in p["lesions"]]
    out[f"test_{group}"] = dict(
        scans=len(rows), lesions=len(lesions),
        tumour_dice=float(np.nanmean([p["tumour_dice"] for p in rows])),
        bins={k: dict(n=sum(lo <= l["volume_ml"] < hi for l in lesions),
                      detected=sum(l["detected"] for l in lesions if lo <= l["volume_ml"] < hi))
              for k, (lo, hi) in BINS.items()})
Path("results/voxel_size_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
