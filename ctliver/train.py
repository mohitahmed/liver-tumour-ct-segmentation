"""Train one model. Safe to interrupt: rerunning the same command resumes.

python -m ctliver.train --name unet2d --slices 1
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .data import CACHE, DEVICE, Patches, load_split
from .inference import keep_largest_component, predict_probabilities, to_input
from .metrics import dice
from .model import UNet, segmentation_loss


def augment(x, y):
    """Random rotation, scaling and shift on the GPU, plus brightness/contrast jitter.

    No flips: the liver is on one side of the body and that is useful information.
    """
    n = len(x)
    angle = (torch.rand(n, device=x.device) * 2 - 1) * math.radians(15)
    scale = 0.85 + 0.3 * torch.rand(n, device=x.device)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, (n, 1, *x.shape[-2:]), align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
    y = torch.nn.functional.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)
    gain = 0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=x.device)
    shift = 0.2 * torch.rand(n, 1, 1, 1, device=x.device) - 0.1
    return x * gain + shift, y[:, 0].long()


def validate(model, cases, slices):
    """Per-patient Dice on the working grid; final scoring uses the original grid."""
    model.eval()
    liver, tumour = [], []
    for c in cases:
        gt = np.load(CACHE / f"{c}_label.npy")
        probs = predict_probabilities(model, np.load(CACHE / f"{c}_image.npy"), slices)
        pred = keep_largest_component(probs.float().argmax(0).byte().numpy())
        liver.append(dice(pred >= 1, gt >= 1))
        if (gt == 2).any():
            tumour.append(dice(pred == 2, gt == 2))
    model.train()
    return float(np.mean(liver)), float(np.mean(tumour))


def save(obj, path):
    torch.save(obj, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--slices", type=int, required=True)
    p.add_argument("--iters", type=int, default=30000)
    p.add_argument("--val-every", type=int, default=1500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    out = Path("outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    split = load_split()
    model = UNet(a.slices).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(DEVICE)
    step, best, history = 0, -1.0, []
    last = out / "last.pt"
    if last.exists():
        s = torch.load(last, map_location=DEVICE, weights_only=True)
        assert s["args"] == vars(a), f"{last} was made with different settings: {s['args']}"
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        scaler.load_state_dict(s["scaler"])
        step, best, history = s["step"], s["best"], s["history"]
        print(f"resumed at {step}", flush=True)

    data = Patches(split["train"], a.slices, a.iters * a.batch, a.seed)
    loader = torch.utils.data.DataLoader(
        data, batch_size=a.batch, sampler=range(step * a.batch, a.iters * a.batch),
        num_workers=a.workers, pin_memory=True, prefetch_factor=4 if a.workers else None)
    model.train()
    total, start = torch.zeros((), device=DEVICE), time.time()
    for x, y in loader:
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - step / a.iters) ** 0.9
        x, y = augment(to_input(x.to(DEVICE, non_blocking=True)), y.to(DEVICE, non_blocking=True))
        with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
            logits = model(x)
        loss = segmentation_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.detach()
        step += 1
        if step % 100 == 0:
            print(f"step {step} {time.time() - start:.0f}s", flush=True)
        if step % a.val_every == 0 or step == a.iters:
            liver, tumour = validate(model, split["val"], a.slices)
            since = step - (history[-1]["step"] if history else 0)
            history.append(dict(step=step, loss=total.item() / since, liver=liver, tumour=tumour))
            total.zero_()
            score = (liver + tumour) / 2
            if score > best:
                best = score
                save(dict(model=model.state_dict(), slices=a.slices, step=step,
                          liver=liver, tumour=tumour), out / "best.pt")
            save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                      step=step, best=best, history=history, args=vars(a)), last)
            Path(f"results/{a.name}_history.json").write_text(json.dumps(history, indent=1))
            print(history[-1], f"best={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
