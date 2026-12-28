import numpy as np
import pytest
import torch

from metrics import MetricAverager, calc_hsi_msi_qnr, calc_metrics, windowed_uiqi_matrix


def test_full_reference_metrics_on_identical_tensors():
    x = torch.rand(2, 16, 16, 16)
    m = calc_metrics(x, x, scale_ratio=4)
    assert m["PSNR"] == pytest.approx(100.0)
    assert m["RMSE"] == pytest.approx(0.0)
    assert m["SAM"] == pytest.approx(0.0, abs=1e-5)
    assert m["ERGAS"] == pytest.approx(0.0, abs=1e-5)
    assert m["SSIM"] == pytest.approx(1.0, abs=1e-5)
    assert m["CC"] == pytest.approx(1.0, abs=1e-5)

    avg = MetricAverager()
    avg.update(m)
    assert avg.average()["PSNR"] == pytest.approx(100.0)


def test_uiqi_identity_is_one_for_constant_reflectance():
    x = np.full((32, 32, 1), 0.23, dtype=np.float32)
    result = windowed_uiqi_matrix(x, x, np.ones(x.shape[:2], dtype=bool), 16)
    assert result[0, 0] == pytest.approx(1.0, abs=1e-9)


def test_qnr_generic_bands_and_scale_ratio():
    rng = np.random.default_rng(19)
    bands, n_msi, scale = 12, 3, 4
    lr = rng.uniform(0.12, 0.82, size=(16, 16, bands)).astype(np.float32)
    srfs = np.zeros((n_msi, bands), dtype=np.float32)
    srfs[0, 0:4] = 0.25
    srfs[1, 4:8] = 0.25
    srfs[2, 8:10] = 0.5
    hr = np.repeat(np.repeat(lr, scale, axis=0), scale, axis=1)
    msi = hr @ srfs.T

    result = calc_hsi_msi_qnr(hr, lr, msi, srfs, window_hr=32)
    assert result["QNR"] == pytest.approx(1.0, abs=3e-5)
    assert result["scale_ratio"] == scale
    assert result["spectral_pair_count"] == bands * (bands - 1) // 2
    assert result["spatial_pair_count"] == 10

    # Distort an uncovered band: Dlambda responds while Ds remains ~0
    distorted = hr.copy()
    distorted[..., -1] = 0.0
    res_dist = calc_hsi_msi_qnr(distorted, lr, msi, srfs, window_hr=32)
    assert res_dist["Dlambda"] > 1e-5
    assert res_dist["Ds"] == pytest.approx(0.0, abs=3e-5)


def test_qnr_accepts_torch_tensors_and_rejects_bad_srf():
    hr = torch.rand(1, 6, 32, 32)
    lr = torch.nn.functional.avg_pool2d(hr, kernel_size=4, stride=4)
    srf = torch.zeros(2, 6)
    srf[0, :3] = 1.0 / 3.0
    srf[1, 3:] = 1.0 / 3.0
    msi = torch.einsum("bchw,mc->bmhw", hr, srf)
    result = calc_hsi_msi_qnr(hr, lr, msi, srf, window_hr=32)
    assert 0.0 <= result["QNR"] <= 1.0

    with pytest.raises(ValueError, match="Expected SRF"):
        calc_hsi_msi_qnr(hr, lr, msi, torch.ones(3, 6), window_hr=32)
