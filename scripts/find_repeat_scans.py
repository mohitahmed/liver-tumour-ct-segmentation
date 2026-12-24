"""Look for repeat scans of the same patient, which LiTS does not label.

Each scan is centred on its liver and compared with every other scan by image correlation plus
liver-shape Dice (maximum 2). Run from the repository root after preprocessing:

python -m scripts.find_repeat_scans
"""
import json

import numpy as np
import torch

from ctliver.data import CACHE, DEVICE, SPLIT, load_split


def features(case):
    image, liver = np.load(CACHE / f"{case}_image.npy"), np.load(CACHE / f"{case}_label.npy") > 0
    z, y, x = (int(v.mean()) for v in np.nonzero(liver))

    def box(a):  # 150 x 240 x 320 mm around the liver centre, averaged to 5 mm voxels
        a = np.pad(a, ((30, 30), (120, 120), (160, 160)))[z:z + 60, y:y + 240, x:x + 320]
        return a[::2].reshape(30, 48, 5, 64, 5).mean((2, 4)).ravel()
    return box(image), box(liver.astype(np.float32)) > 0.5


def similarity(cases):
    images, livers = zip(*map(features, cases))
    v = torch.tensor(np.array(images), device=DEVICE, dtype=torch.float32)
    v -= v.mean(1, keepdim=True)
    v /= v.norm(dim=1, keepdim=True)
    m = torch.tensor(np.array(livers), device=DEVICE, dtype=torch.float32)
    size = m.sum(1)
    return (v @ v.T + 2 * (m @ m.T) / (size + size[:, None])).cpu().numpy()


if __name__ == "__main__":
    cases = list(json.loads((CACHE / "meta.json").read_text()))
    s = similarity(cases)
    i, j = np.triu_indices(len(cases), 1)
    print("All pairs: median %.2f, 99.5th percentile %.2f" % (np.median(s[i, j]), np.percentile(s[i, j], 99.5)))
    for k in np.argsort(-s[i, j])[:25]:
        print(f"{cases[i[k]]:>10} {cases[j[k]]:>10} {s[i[k], j[k]]:.2f}")
    if SPLIT.exists():
        split = {k: [cases.index(c) for c in v] for k, v in load_split().items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            block = s[np.ix_(split[a], split[b])]
            p = np.unravel_index(block.argmax(), block.shape)
            print(f"closest {a}-{b} pair: {cases[split[a][p[0]]]} {cases[split[b][p[1]]]} {block.max():.2f}")
