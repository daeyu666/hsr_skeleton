import math

import numpy as np
import torch

from degradations import build_degradation
from losses import (
    BaseHSRLoss,
    DataConsistencyLoss,
    NormalizedSpectralL1Loss,
    SAMLoss,
    SRFRegionSpectralLoss,
    SpectralDirectionLoss,
    SpectralGradientLoss,
    VisibleSAMLoss,
)


def test_sam_loss_identical_low_energy_spectra_are_zero():
    spectrum = torch.tensor([1e-4, 2e-4, 3e-4, 4e-4], dtype=torch.float32)
    target = spectrum.view(1, 4, 1, 1)
    assert SAMLoss()(target.clone(), target).item() < 1e-6


def test_sam_loss_orthogonal_spectra_are_pi_over_two():
    pred = torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float32)
    target = torch.tensor([[[[0.0]], [[1.0]]]], dtype=torch.float32)
    assert math.isclose(SAMLoss()(pred, target).item(), math.pi / 2.0, abs_tol=1e-6)


def test_sam_loss_all_zero_pair_is_zero():
    pred = torch.zeros((1, 8, 2, 2), dtype=torch.float32)
    assert SAMLoss()(pred, torch.zeros_like(pred)).item() == 0.0


def test_spectral_losses_are_zero_on_identical_inputs():
    x = torch.rand(2, 16, 8, 8)
    assert SpectralGradientLoss()(x, x).item() == 0.0
    assert SpectralDirectionLoss()(x, x).item() < 1e-6
    assert NormalizedSpectralL1Loss()(x, x).item() < 1e-6
    wavelengths = np.linspace(400.0, 900.0, 16)
    assert VisibleSAMLoss(wavelengths)(x, x).item() < 1e-6
    srf = np.zeros((3, 16), dtype=np.float32)
    srf[0, 0:5] = 0.2
    srf[1, 5:10] = 0.2
    srf[2, 10:16] = 1.0 / 6.0
    assert SRFRegionSpectralLoss(srf)(x, x).item() < 1e-6


def test_data_consistency_loss_with_physical_degradation_and_srf():
    x = torch.rand(2, 12, 16, 16)
    srf = np.zeros((4, 12), dtype=np.float32)
    for i in range(4):
        srf[i, i * 3 : (i + 1) * 3] = 1.0 / 3.0
    deg = build_degradation("physical", scale_ratio=4, mtf_nyquist=0.2)
    with torch.no_grad():
        lr = deg.degrade(x)
        msi = torch.einsum("bchw,mc->bmhw", x, torch.from_numpy(srf))
    dc = DataConsistencyLoss(
        scale_ratio=4,
        n_select_bands=4,
        srf_weights=srf,
        degradation_operator=deg,
    )
    assert dc(x, lr, msi).item() < 1e-6


def test_base_hsr_loss_returns_total_and_dict():
    x = torch.rand(1, 8, 16, 16)
    srf = np.zeros((2, 8), dtype=np.float32)
    srf[0, :4] = 0.25
    srf[1, 4:] = 0.25
    deg = build_degradation("gaussian_bicubic", scale_ratio=4)
    lr = deg.degrade(x)
    msi = torch.einsum("bchw,mc->bmhw", x, torch.from_numpy(srf))
    criterion = BaseHSRLoss(
        scale_ratio=4,
        n_select_bands=2,
        srf_weights=srf,
        degradation_operator=deg,
    )
    total, stats = criterion(x, x, lr, msi)
    assert total.item() < 1e-5
    assert {"loss", "l1", "sam", "dc", "sgrad", "sdir", "ns_l1", "srf_region"} == set(stats)
