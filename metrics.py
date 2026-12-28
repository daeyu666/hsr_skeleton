"""Full-reference and no-reference (HSI-MSI QNR) evaluation metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


def _prepare_metric_pair(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use one consistent [0, 1] evaluation domain for every FR metric."""
    pred = torch.clamp(pred.detach().float(), 0.0, 1.0)
    target = torch.clamp(target.detach().float(), 0.0, 1.0)
    return pred, target


def calc_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred, target = _prepare_metric_pair(pred, target)
    mse = F.mse_loss(pred, target).item()
    return math.sqrt(max(mse, 0.0))


def calc_psnr(pred: torch.Tensor, target: torch.Tensor, max_value: float = 1.0) -> float:
    rmse = calc_rmse(pred, target)
    if rmse <= 1e-12:
        return 100.0
    return 20.0 * math.log10(max_value / rmse)


def calc_sam(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    """Mean spectral angle in degrees over pixels with valid non-zero spectra."""
    pred, target = _prepare_metric_pair(pred, target)

    pred_norm = torch.linalg.vector_norm(pred, dim=1, keepdim=True)
    target_norm = torch.linalg.vector_norm(target, dim=1, keepdim=True)

    valid = (pred_norm.squeeze(1) > eps) & (target_norm.squeeze(1) > eps)
    if not torch.any(valid):
        return 0.0

    pred_unit = pred / pred_norm.clamp_min(eps)
    target_unit = target / target_norm.clamp_min(eps)

    # 2*atan2(||u-v||, ||u+v||) avoids float32 acos cancellation near 0 degrees.
    chord = torch.linalg.vector_norm(pred_unit - target_unit, dim=1)[valid]
    anti_chord = torch.linalg.vector_norm(pred_unit + target_unit, dim=1)[valid].clamp_min(eps)
    angle = 2.0 * torch.atan2(chord, anti_chord) * 180.0 / math.pi
    return torch.mean(angle).item()


def calc_cc(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    pred, target = _prepare_metric_pair(pred, target)

    b, c, _, _ = pred.shape
    pred = pred.view(b, c, -1)
    target = target.view(b, c, -1)

    pred_centered = pred - pred.mean(dim=2, keepdim=True)
    target_centered = target - target.mean(dim=2, keepdim=True)

    numerator = torch.sum(pred_centered * target_centered, dim=2)
    denominator = torch.sqrt(
        torch.sum(pred_centered ** 2, dim=2)
        * torch.sum(target_centered ** 2, dim=2)
    ).clamp_min(eps)

    return torch.mean(numerator / denominator).item()


def calc_ergas(
    pred: torch.Tensor,
    target: torch.Tensor,
    scale_ratio: int,
    eps: float = 1e-8,
) -> float:
    pred, target = _prepare_metric_pair(pred, target)

    rmse_per_band = torch.sqrt(torch.mean((pred - target) ** 2, dim=(0, 2, 3)))
    mean_target = torch.mean(target, dim=(0, 2, 3)).abs().clamp_min(eps)

    ergas = 100.0 / scale_ratio * torch.sqrt(
        torch.mean((rmse_per_band / mean_target) ** 2)
    )
    return ergas.item()


def calc_ssim_simple(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """Simplified global-statistics SSIM in the shared [0, 1] domain."""
    pred, target = _prepare_metric_pair(pred, target)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu_x = pred.mean()
    mu_y = target.mean()
    sigma_x = pred.var(unbiased=False)
    sigma_y = target.var(unbiased=False)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean()

    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2) + eps
    )
    return ssim.item()


def calc_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    scale_ratio: int,
) -> Dict[str, float]:
    """Compute all full-reference metrics for BxCxHxW tensors in [0, 1]."""
    return {
        "PSNR": calc_psnr(pred, target),
        "RMSE": calc_rmse(pred, target),
        "SAM": calc_sam(pred, target),
        "ERGAS": calc_ergas(pred, target, scale_ratio),
        "SSIM": calc_ssim_simple(pred, target),
        "CC": calc_cc(pred, target),
    }


def _to_hwc_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert HxWxC numpy array or CxHxW / 1xCxHxW tensor to HxWxC numpy."""
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError(
                    f"Expected batch size 1 for QNR tensor input, got shape={arr.shape}"
                )
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3-D cube, got shape={arr.shape}")
        return np.transpose(arr, (1, 2, 0))
    return np.asarray(x)


def windowed_uiqi_matrix(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray,
    window: int,
    min_valid_fraction: float = 0.8,
) -> np.ndarray:
    """Return all channel-pair UIQI, weighted by valid pixels across windows.

    Args:
        a: HxWxC array.
        b: HxWxD array.
        mask: HxW boolean validity mask.
        window: Non-overlapping local window size.
        min_valid_fraction: Minimum valid-pixel fraction required per window.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    mask = np.asarray(mask, dtype=bool)
    if a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2] or mask.shape != a.shape[:2]:
        raise ValueError("UIQI expects matching spatial HxWxC, HxWxD and 2D mask")
    h, w, c = a.shape
    d = b.shape[2]
    acc = np.zeros((c, d), dtype=np.float64)
    total_weight = 0
    for y in range(0, h, window):
        for x in range(0, w, window):
            aa0 = a[y:y + window, x:x + window]
            bb0 = b[y:y + window, x:x + window]
            vmask = (
                mask[y:y + window, x:x + window]
                & np.isfinite(aa0).all(axis=2)
                & np.isfinite(bb0).all(axis=2)
            )
            n = int(vmask.sum())
            if n < 8 or n / vmask.size < min_valid_fraction:
                continue
            aa = np.asarray(aa0[vmask], dtype=np.float64)
            bb = np.asarray(bb0[vmask], dtype=np.float64)
            mu_a = aa.mean(axis=0)
            mu_b = bb.mean(axis=0)
            ca = aa - mu_a[None, :]
            cb = bb - mu_b[None, :]
            var_a = np.mean(ca * ca, axis=0)
            var_b = np.mean(cb * cb, axis=0)
            cov = (ca.T @ cb) / n
            luminance = (
                2.0 * mu_a[:, None] * mu_b[None, :]
                / (mu_a[:, None] ** 2 + mu_b[None, :] ** 2 + 1e-12)
            )
            varsum = var_a[:, None] + var_b[None, :]
            contrast = np.divide(
                2.0 * cov,
                varsum,
                out=np.ones_like(cov),
                where=varsum >= 1e-12,
            )
            acc += np.clip(luminance * contrast, -1.0, 1.0) * n
            total_weight += n
    if total_weight == 0:
        raise ValueError("No valid local UIQI windows; check input validity mask")
    return acc / total_weight


def calc_hsi_msi_qnr(
    fused: np.ndarray | torch.Tensor,
    observed_lr_hsi: np.ndarray | torch.Tensor,
    observed_hr_msi: np.ndarray | torch.Tensor,
    srf_weights: np.ndarray | torch.Tensor,
    *,
    valid_hr: Optional[np.ndarray] = None,
    gains: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
    window_hr: int = 32,
    min_valid_fraction: float = 0.8,
    support_fraction: float = 0.01,
) -> Dict[str, Any]:
    """Full-resolution HSI-MSI QNR using original LR-HSI and HR-MSI observations.

    No panchromatic image and no SRF projection of the fused HSI are used:
      - Dlambda: mean |Q(F_i, F_j) - Q(H_i, H_j)| over all i < j HSI band pairs.
      - Ds: mean_j mean_{i in S_j} |Q(F_i, M_j) - Q(H_i, L(M)_j)|, where S_j is
        the subset of HSI bands with SRF response >= support_fraction * peak(j)
        and L(M) is block area-averaged MSI at the LR-HSI resolution.
      - QNR = max(0, 1 - Dlambda) * max(0, 1 - Ds).

    Accepts HxWxC numpy arrays or CxHxW / 1xCxHxW torch tensors.
    """
    f = _to_hwc_numpy(fused)
    hsi = _to_hwc_numpy(observed_lr_hsi)
    msi = _to_hwc_numpy(observed_hr_msi)
    r = (
        srf_weights.detach().cpu().numpy().astype(np.float64)
        if torch.is_tensor(srf_weights)
        else np.asarray(srf_weights, dtype=np.float64)
    )

    if f.ndim != 3 or hsi.ndim != 3 or msi.ndim != 3 or r.ndim != 2:
        raise ValueError("Expected 3-D cubes (fused, lr_hsi, hr_msi) and 2-D SRF weights (M, C)")

    height, width, bands = f.shape
    if bands < 2:
        raise ValueError(f"QNR requires at least 2 HSI bands, got {bands}")

    n_msi = msi.shape[2]
    if msi.shape[:2] != (height, width):
        raise ValueError(
            f"HR-MSI spatial size {msi.shape[:2]} must match fused HSI {(height, width)}"
        )
    if r.shape != (n_msi, bands):
        raise ValueError(
            f"Expected SRF shape {(n_msi, bands)}, got {r.shape}"
        )
    if not np.isfinite(r).all() or (r < 0).any() or not np.allclose(r.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("SRF weights must be finite, nonnegative, and row-normalized to 1")

    lr_h, lr_w, lr_bands = hsi.shape
    if lr_bands != bands or lr_h == 0 or lr_w == 0:
        raise ValueError(
            f"LR-HSI band count ({lr_bands}) must match fused HSI ({bands})"
        )
    if height % lr_h != 0 or width % lr_w != 0 or (height // lr_h) != (width // lr_w):
        raise ValueError(
            f"Fused size {(height, width)} must be an integer isotropic multiple of LR-HSI {(lr_h, lr_w)}"
        )
    scale_ratio = height // lr_h
    if scale_ratio < 1:
        raise ValueError("scale_ratio must be >= 1")

    if valid_hr is None:
        mask = np.ones((height, width), dtype=bool)
    else:
        mask = np.asarray(valid_hr, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(f"Expected mask shape {(height, width)}, got {mask.shape}")

    if not isinstance(window_hr, int) or window_hr < scale_ratio or window_hr % scale_ratio != 0:
        raise ValueError(
            f"window_hr ({window_hr}) must be an integer >= scale_ratio ({scale_ratio}) and divisible by scale_ratio"
        )
    lr_win = window_hr // scale_ratio
    if lr_win < 4:
        raise ValueError(f"LR window size ({lr_win}) must be >= 4")
    if not 0 < min_valid_fraction <= 1:
        raise ValueError("min_valid_fraction must lie in (0, 1]")
    if not 0 < support_fraction < 1:
        raise ValueError("support_fraction must lie in (0, 1)")

    gain = np.ones(n_msi, dtype=np.float32) if gains is None else np.asarray(gains, dtype=np.float32)
    bias = np.zeros(n_msi, dtype=np.float32) if biases is None else np.asarray(biases, dtype=np.float32)
    if (
        gain.shape != (n_msi,)
        or bias.shape != (n_msi,)
        or not np.isfinite(gain).all()
        or not np.isfinite(bias).all()
    ):
        raise ValueError(f"Radiometry requires {n_msi} finite gains and biases")

    calibrated_msi = msi.astype(np.float32) * gain[None, None, :] + bias[None, None, :]
    msi_lr = calibrated_msi.reshape(
        lr_h, scale_ratio, lr_w, scale_ratio, n_msi
    ).mean(axis=(1, 3))
    mask_lr = mask.reshape(lr_h, scale_ratio, lr_w, scale_ratio).all(axis=(1, 3))

    # Spectral distortion across all HSI band pairs
    q_f = windowed_uiqi_matrix(f, f, mask, window_hr, min_valid_fraction)
    q_h = windowed_uiqi_matrix(hsi, hsi, mask_lr, lr_win, min_valid_fraction)
    pairs = np.triu_indices(bands, k=1)
    d_lambda = float(np.abs(q_f[pairs] - q_h[pairs]).mean())

    # Spatial distortion against original HR-MSI within SRF-supported HSI bands
    q_fm = windowed_uiqi_matrix(f, calibrated_msi, mask, window_hr, min_valid_fraction)
    q_hm = windowed_uiqi_matrix(hsi, msi_lr, mask_lr, lr_win, min_valid_fraction)
    support = r >= (r.max(axis=1, keepdims=True) * support_fraction)
    spatial_per_channel = []
    coverage_counts = []
    for j in range(n_msi):
        candidates = np.flatnonzero(support[j])
        if not len(candidates):
            raise ValueError(f"SRF band {j} has no supported HSI wavelengths")
        coverage_counts.append(int(len(candidates)))
        spatial_per_channel.append(
            float(np.abs(q_fm[candidates, j] - q_hm[candidates, j]).mean())
        )
    d_s = float(np.mean(spatial_per_channel))

    return {
        "QNR": float(max(0.0, 1.0 - d_lambda) * max(0.0, 1.0 - d_s)),
        "Dlambda": d_lambda,
        "Ds": d_s,
        "scale_ratio": int(scale_ratio),
        "spectral_pair_count": int(bands * (bands - 1) // 2),
        "spatial_pair_count": int(sum(coverage_counts)),
        "spatial_support_counts": coverage_counts,
        "spatial_per_msi_band": spatial_per_channel,
        "srf_support_fraction_of_peak": float(support_fraction),
        "high_window": int(window_hr),
        "low_window": int(lr_win),
        "window_min_valid_fraction": float(min_valid_fraction),
        "high_valid_pixels": int(mask.sum()),
        "low_valid_pixels": int(mask_lr.sum()),
    }


class MetricAverager:
    def __init__(self):
        self.data: Dict[str, list[float]] = {}

    def update(self, metric_dict: Dict[str, float]):
        for key, value in metric_dict.items():
            if key not in self.data:
                self.data[key] = []
            self.data[key].append(float(value))

    def average(self) -> Dict[str, float]:
        return {
            key: float(np.mean(values))
            for key, values in self.data.items()
        }

    def reset(self):
        self.data = {}
