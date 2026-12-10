"""Milestone 0: the environment works and the Apple GPU gives the same answers as the CPU."""

import pytest
import torch
import torch.nn.functional as F

from nca.device import get_device

MPS = torch.backends.mps.is_available()


def test_explicit_device_is_respected():
    assert get_device("cpu") == torch.device("cpu")


def test_default_device_prefers_mps():
    expected = "mps" if MPS else "cpu"
    assert get_device().type == expected


@pytest.mark.skipif(not MPS, reason="needs an Apple GPU (mps backend)")
def test_mps_convolution_matches_cpu():
    # Shapes like our CA: a batch of 8 grids, 16 channels per cell, 72x72 cells.
    torch.manual_seed(0)
    x = torch.randn(8, 16, 72, 72)
    w = torch.randn(32, 16, 3, 3)

    on_cpu = F.conv2d(x, w, padding=1)
    on_mps = F.conv2d(x.to("mps"), w.to("mps"), padding=1)

    assert on_mps.device.type == "mps"
    # The two devices sum in different orders, so expect tiny float32 rounding
    # differences, not bit-identical results.
    torch.testing.assert_close(on_mps.cpu(), on_cpu, rtol=1e-4, atol=1e-4)
