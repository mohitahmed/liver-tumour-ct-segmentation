"""Whole-volume prediction."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .data import DEVICE, argmax_resampled
from .metrics import CONN
from .model import UNet


def load_model(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = UNet(ckpt["slices"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt


def to_input(x):
    return x.float() / 127.5 - 1


@torch.no_grad()
def predict_probabilities(model, image, slices, batch=8):
    """uint8 (z, y, x) volume on the working grid -> float16 (class, z, y, x) on the CPU."""
    nz, h, w = image.shape
    vol = torch.from_numpy(np.array(image)).to(DEVICE)
    offsets = torch.arange(slices, device=DEVICE) - slices // 2
    pad = (0, -w % UNet.stride, 0, -h % UNet.stride)
    out = torch.empty((3, nz, h, w), dtype=torch.float16)
    for a in range(0, nz, batch):
        z = torch.arange(a, min(a + batch, nz), device=DEVICE)
        x = vol[(z[:, None] + offsets).clamp(0, nz - 1)]
        x = to_input(F.pad(x, pad))
        with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
            logits = model(x)
        out[:, a:a + batch] = logits.float().softmax(1)[..., :h, :w].movedim(1, 0).half().cpu()
    return out


def keep_largest_component(label):
    """Keep the largest connected liver-plus-tumour component; the liver is one organ."""
    lab, n = ndimage.label(label > 0, CONN)
    if n <= 1:
        return label
    size = np.bincount(lab.ravel())
    size[0] = 0
    return np.where(lab == size.argmax(), label, 0).astype(np.uint8)


def segment(model, image, slices, shape):
    """Predict on the working grid and return labels on the original `shape`."""
    probs = predict_probabilities(model, image, slices)
    return keep_largest_component(argmax_resampled(probs, shape))
