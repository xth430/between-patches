"""CPU checks.  python -m pytest -q tests"""
import math

import pytest
import torch

from nvs.lvsm import LVSMDecoderOnlyModel
from nvs.recipes import model_config
from pos_enc.patch_harmonic import PERIODS_PX, uv_frequencies
from pos_enc.utils.functional import Camera


def test_harmonics_make_whole_turns_per_patch():
    turns = uv_frequencies(PERIODS_PX, 8.0) / (2 * math.pi)  # turns per patch, finest first
    assert torch.allclose(turns[:2], torch.tensor([2.0, 1.0]))
    assert (turns[2:] < 0.5).all()  # the other six are below the Nyquist limit of the patch grid


@pytest.mark.parametrize("method", ["worldrope", "harmonic"])
def test_train_step(method):
    torch.manual_seed(0)
    cfg = model_config(method, resolution=32)
    cfg.encoder.num_layers = 2
    model = LVSMDecoderOnlyModel(cfg)
    c2w = torch.eye(4).repeat(1, 3, 1, 1)
    c2w[0, 1:, 0, 3] = torch.tensor([0.2, 0.4])
    K = torch.tensor([[30.0, 0, 16], [0, 30.0, 16], [0, 0, 1]]).repeat(1, 3, 1, 1)
    ref, tar = (Camera(K=K[:, s], camtoworld=c2w[:, s], width=32, height=32) for s in (slice(0, 2), slice(2, 3)))
    out = model(torch.rand(1, 2, 32, 32, 3), ref, tar)
    out.square().mean().backward()
    assert out.shape == (1, 1, 32, 32, 3)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
