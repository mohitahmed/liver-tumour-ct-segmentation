"""A plain 2D U-Net. `slices` input channels: 1 for the 2D baseline, 5 for 2.5D."""
import torch
from torch import nn


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
        nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    stride = 16

    def __init__(self, slices, classes=3, width=32):
        super().__init__()
        w = [width * 2**i for i in range(5)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([slices] + w[:-1], w))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(w[:-1], w[1:]))
        self.merge = nn.ModuleList(block(2 * a, a) for a in w[:-1])
        self.head = nn.Conv2d(width, classes, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(4)):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def segmentation_loss(logits, target):
    """Cross-entropy plus soft Dice on liver and tumour, with Dice pooled over the batch."""
    logits = logits.float()
    ce = nn.functional.cross_entropy(logits, target)
    p = logits.softmax(1)[:, 1:]
    t = nn.functional.one_hot(target, logits.shape[1]).movedim(-1, 1)[:, 1:].float()
    inter, total = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    return ce + 1 - ((2 * inter + 1) / (total + 1)).mean()
