import numpy as np
import torch

from ctliver.inference import keep_largest_component, predict_probabilities
from ctliver.data import DEVICE
from ctliver.model import UNet, segmentation_loss


def test_whole_volume_prediction_shape_and_probabilities():
    for slices in (1, 5):
        model = UNet(slices, width=8).to(DEVICE).eval()
        p = predict_probabilities(model, np.zeros((11, 50, 70), np.uint8), slices, batch=4)
        assert p.shape == (3, 11, 50, 70)
        assert torch.allclose(p.float().sum(0), torch.ones(11, 50, 70), atol=5e-3)


def test_loss_is_near_zero_when_right_and_large_when_wrong():
    y = torch.randint(0, 3, (2, 16, 16))
    good = torch.nn.functional.one_hot(y, 3).movedim(-1, 1) * 40.0
    assert segmentation_loss(good, y) < 0.01
    assert segmentation_loss(-good, y) > 1


def test_keep_largest_component():
    lab = np.zeros((10, 20, 20), np.uint8)
    lab[2:8, 2:12, 2:12] = 1
    lab[4:6, 4:6, 4:6] = 2
    lab[1, 18, 18] = 2
    out = keep_largest_component(lab)
    assert out[1, 18, 18] == 0 and (out == 2).sum() == 8


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    x = torch.zeros(4, 1, 64, 64, device=DEVICE)
    y = torch.zeros(4, 64, 64, dtype=torch.long, device=DEVICE)
    y[:, 10:50, 10:50], y[:, 20:30, 20:30] = 1, 2
    x[:, 0] = y.float() - 1 + 0.1 * torch.randn_like(y.float())
    model = UNet(1, width=8).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(150):
        loss = segmentation_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert (model(x).argmax(1) == y).float().mean() > 0.99
