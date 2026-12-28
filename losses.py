"""Reusable spectral and data-consistency losses for HSI-MSI fusion SR."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from degradations.base import BaseDegradation


class SAMLoss(nn.Module):
    """Numerically stable spectral-angle loss for BxCxHxW HSI tensors."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()

        pred_norm = torch.linalg.vector_norm(
            pred, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)
        target_norm = torch.linalg.vector_norm(
            target, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)

        pred_unit = pred / pred_norm
        target_unit = target / target_norm

        # 2*atan2(||u-v||, ||u+v||) is the spectral angle for unit vectors,
        # avoiding acos/epsilon bias at small spectral magnitudes.
        chord = torch.linalg.vector_norm(pred_unit - target_unit, ord=2, dim=1)
        anti_chord = torch.linalg.vector_norm(
            pred_unit + target_unit, ord=2, dim=1
        ).clamp_min(self.eps)
        return (2.0 * torch.atan2(chord, anti_chord)).mean()


class SpectralGradientLoss(nn.Module):
    """L1 consistency on first-order spectral gradients between adjacent bands."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_grad = pred[:, 1:, :, :] - pred[:, :-1, :, :]
        target_grad = target[:, 1:, :, :] - target[:, :-1, :, :]
        return self.l1(pred_grad, target_grad)


class SpectralDirectionLoss(nn.Module):
    """Smooth cosine-distance spectral direction loss (1 - cos)."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        pred_norm = torch.linalg.vector_norm(
            pred, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)
        target_norm = torch.linalg.vector_norm(
            target, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)

        pred_dir = pred / pred_norm
        target_dir = target / target_norm
        cos = torch.sum(pred_dir * target_dir, dim=1).clamp(-1.0, 1.0)
        return (1.0 - cos).mean()


class NormalizedSpectralL1Loss(nn.Module):
    """L1 loss between per-pixel L2-normalized spectral curves."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        pred_norm = torch.linalg.vector_norm(
            pred, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)
        target_norm = torch.linalg.vector_norm(
            target, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)

        return self.l1(pred / pred_norm, target / target_norm)


class VisibleSAMLoss(nn.Module):
    """Spectral-angle loss restricted to a wavelength sub-range (default 430-700 nm)."""

    def __init__(
        self,
        wavelengths,
        wl_min: float = 430.0,
        wl_max: float = 700.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        wl = np.asarray(wavelengths, dtype=np.float32).reshape(-1)
        indices = np.where((wl >= wl_min) & (wl <= wl_max))[0]
        if len(indices) == 0:
            raise ValueError(
                f"No spectral bands found in [{wl_min}, {wl_max}] nm."
            )
        self.register_buffer("indices", torch.from_numpy(indices).long())
        self.sam = SAMLoss(eps=eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        indices = self.indices.to(pred.device)
        return self.sam(
            pred.index_select(1, indices),
            target.index_select(1, indices),
        )


class SRFRegionSpectralLoss(nn.Module):
    """Spectral shape consistency inside each MSI band's SRF support region."""

    def __init__(
        self,
        srf_weights=None,
        threshold_ratio: float = 0.05,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.threshold_ratio = float(threshold_ratio)
        self.eps = float(eps)
        self.l1 = nn.L1Loss()

        if srf_weights is None:
            self.register_buffer("srf_weights", torch.empty(0))
        else:
            self.register_buffer(
                "srf_weights",
                torch.as_tensor(srf_weights, dtype=torch.float32),
            )

    def _normalize_region(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(
            x, ord=2, dim=1, keepdim=True
        ).clamp_min(self.eps)
        return x / norm

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.srf_weights.numel() == 0:
            return pred.new_tensor(0.0)

        pred = pred.float()
        target = target.float()
        srf_weights = self.srf_weights.to(device=pred.device, dtype=pred.dtype)

        total_loss = pred.new_tensor(0.0)
        valid_count = 0
        for i in range(srf_weights.shape[0]):
            weight = srf_weights[i]
            threshold = torch.max(weight) * self.threshold_ratio
            indices = torch.nonzero(weight > threshold, as_tuple=False).view(-1)
            if indices.numel() < 2:
                continue

            pred_region = self._normalize_region(pred.index_select(1, indices))
            target_region = self._normalize_region(target.index_select(1, indices))
            total_loss = total_loss + self.l1(pred_region, target_region)
            valid_count += 1

        if valid_count == 0:
            return pred.new_tensor(0.0)
        return total_loss / valid_count


class DataConsistencyLoss(nn.Module):
    """Observation consistency loss against LR-HSI and HR-MSI.

    Spatial degradation:
        Uses ``degradation_operator.degrade(pred_hsi)`` when provided;
        otherwise falls back to bicubic interpolation to ``lr_hsi`` size.

    Spectral degradation:
        Uses ``srf_weights`` projection when provided (SRF mode);
        otherwise uniformly selects ``n_select_bands`` bands (uniform mode).
    """

    def __init__(
        self,
        scale_ratio: int,
        n_select_bands: int,
        srf_weights=None,
        degradation_operator: Optional[BaseDegradation] = None,
    ):
        super().__init__()
        self.scale_ratio = int(scale_ratio)
        self.n_select_bands = int(n_select_bands)
        self.degradation_operator = degradation_operator
        self.l1 = nn.L1Loss()

        if srf_weights is None:
            self.register_buffer("srf_weights", torch.empty(0))
        else:
            self.register_buffer(
                "srf_weights",
                torch.as_tensor(srf_weights, dtype=torch.float32),
            )

    def forward(
        self,
        pred_hsi: torch.Tensor,
        lr_hsi: torch.Tensor,
        hr_msi: torch.Tensor,
    ) -> torch.Tensor:
        if self.degradation_operator is not None:
            pred_lr = self.degradation_operator.degrade(pred_hsi)
        else:
            pred_lr = F.interpolate(
                pred_hsi,
                size=lr_hsi.shape[-2:],
                mode="bicubic",
                align_corners=False,
            )

        if self.srf_weights.numel() > 0:
            srf = self.srf_weights.to(device=pred_hsi.device, dtype=pred_hsi.dtype)
            pred_msi = torch.einsum("bchw,mc->bmhw", pred_hsi, srf)
        else:
            indices = torch.linspace(
                0,
                pred_hsi.shape[1] - 1,
                self.n_select_bands,
                device=pred_hsi.device,
            ).round().long()
            pred_msi = pred_hsi.index_select(1, indices)

        return self.l1(pred_lr, lr_hsi) + self.l1(pred_msi, hr_msi)


class BaseHSRLoss(nn.Module):
    """Combined spatial + spectral + observation-consistency loss for HSR."""

    def __init__(
        self,
        scale_ratio: int,
        n_select_bands: int,
        lambda_l1: float = 1.0,
        lambda_sam: float = 0.2,
        lambda_dc: float = 0.1,
        lambda_sgrad: float = 0.05,
        lambda_sdir: float = 0.2,
        lambda_ns_l1: float = 0.5,
        lambda_srf_region: float = 0.3,
        srf_weights=None,
        degradation_operator: Optional[BaseDegradation] = None,
    ):
        super().__init__()
        self.lambda_l1 = float(lambda_l1)
        self.lambda_sam = float(lambda_sam)
        self.lambda_dc = float(lambda_dc)
        self.lambda_sgrad = float(lambda_sgrad)
        self.lambda_sdir = float(lambda_sdir)
        self.lambda_ns_l1 = float(lambda_ns_l1)
        self.lambda_srf_region = float(lambda_srf_region)

        self.l1 = nn.L1Loss()
        self.sam = SAMLoss()
        self.dc = DataConsistencyLoss(
            scale_ratio=scale_ratio,
            n_select_bands=n_select_bands,
            srf_weights=srf_weights,
            degradation_operator=degradation_operator,
        )
        self.sgrad = SpectralGradientLoss()
        self.sdir = SpectralDirectionLoss()
        self.ns_l1 = NormalizedSpectralL1Loss()
        self.srf_region = SRFRegionSpectralLoss(srf_weights=srf_weights)

    def forward(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        lr_hsi: torch.Tensor,
        hr_msi: torch.Tensor,
    ):
        zero = pred.new_tensor(0.0)
        loss_l1 = self.l1(pred, gt) if self.lambda_l1 != 0 else zero
        loss_sam = self.sam(pred, gt) if self.lambda_sam != 0 else zero
        loss_dc = self.dc(pred, lr_hsi, hr_msi) if self.lambda_dc != 0 else zero
        loss_sgrad = self.sgrad(pred, gt) if self.lambda_sgrad != 0 else zero
        loss_sdir = self.sdir(pred, gt) if self.lambda_sdir != 0 else zero
        loss_ns_l1 = self.ns_l1(pred, gt) if self.lambda_ns_l1 != 0 else zero
        loss_srf_region = (
            self.srf_region(pred, gt) if self.lambda_srf_region != 0 else zero
        )

        loss = (
            self.lambda_l1 * loss_l1
            + self.lambda_sam * loss_sam
            + self.lambda_dc * loss_dc
            + self.lambda_sgrad * loss_sgrad
            + self.lambda_sdir * loss_sdir
            + self.lambda_ns_l1 * loss_ns_l1
            + self.lambda_srf_region * loss_srf_region
        )

        loss_dict = {
            "loss": loss.detach(),
            "l1": loss_l1.detach(),
            "sam": loss_sam.detach(),
            "dc": loss_dc.detach(),
            "sgrad": loss_sgrad.detach(),
            "sdir": loss_sdir.detach(),
            "ns_l1": loss_ns_l1.detach(),
            "srf_region": loss_srf_region.detach(),
        }
        return loss, loss_dict


__all__ = [
    "SAMLoss",
    "SpectralGradientLoss",
    "SpectralDirectionLoss",
    "NormalizedSpectralL1Loss",
    "VisibleSAMLoss",
    "SRFRegionSpectralLoss",
    "DataConsistencyLoss",
    "BaseHSRLoss",
]
