"""The patch-harmonic (u, v) frequencies, written as spatial periods in pixels (256 px images, 8 px patches).

Six log-spaced periods from 1182 to 20 px, plus the first two patch harmonics, 8 and 4 px.  From one patch center to the
next, the harmonics turn by whole rotations, so they only act on sub-patch offsets, which appear when a key from another
view is projected into the query image.
"""
import math

import torch

PERIODS_PX = tuple(1182.0 * (20.0 / 1182.0) ** (i / 5) for i in range(6)) + (8.0, 4.0)


def uv_frequencies(periods_px, patch_px: float) -> torch.Tensor:
    """periods (px) -> frequencies (rad / patch), in WorldRoPE's order (descending frequency)"""
    return torch.tensor([2 * math.pi * patch_px / p for p in sorted(periods_px)], dtype=torch.float32)
