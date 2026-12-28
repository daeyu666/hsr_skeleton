import pytest
import torch

from degradations import build_degradation, sigma_from_mtf_nyquist


def test_physical_and_gaussian_bicubic_shapes():
    x = torch.rand(2, 8, 32, 32)
    for mode in ("physical", "gaussian_bicubic"):
        op = build_degradation(mode, scale_ratio=4)
        y = op.degrade(x)
        assert y.shape == (2, 8, 8, 8)
        assert torch.isfinite(y).all()


def test_sigma_from_mtf_nyquist_is_positive_and_monotonic():
    s_sharp = sigma_from_mtf_nyquist(4, 0.4)
    s_blur = sigma_from_mtf_nyquist(4, 0.1)
    assert 0.0 < s_sharp < s_blur


def test_unknown_degradation_mode_raises():
    with pytest.raises(ValueError, match="Unsupported degradation mode"):
        build_degradation("unknown_mode", scale_ratio=4)
