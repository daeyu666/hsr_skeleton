"""Minimal entry point demonstrating how to wire the reusable HSR skeleton."""

from config import parse_args, print_config
from data_loader import build_hsi_degradation, build_train_val_test_loaders
from losses import BaseHSRLoss
from metrics import MetricAverager, calc_hsi_msi_qnr, calc_metrics
from utils import get_device, set_seed


def main():
    cfg = parse_args()
    print_config(cfg)
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    # 1. Data loaders (train / val / test)
    train_loader, val_loader, test_loader, info = build_train_val_test_loaders(cfg)
    degradation = build_hsi_degradation(cfg).to(device)

    print("\nDataset info:")
    for key, value in info.items():
        if key not in ("srf_weights", "hsi_wavelengths"):
            print(f"  {key}: {value}")

    # 2. Model (implement your own architecture under models/)
    # from models.your_model import YourModel
    # model = YourModel(
    #     n_bands=info["n_bands"],
    #     n_select_bands=info["n_select_bands"],
    #     scale_ratio=cfg.scale_ratio,
    # ).to(device)

    # 3. Loss (pick individual losses or use BaseHSRLoss)
    criterion = BaseHSRLoss(
        scale_ratio=cfg.scale_ratio,
        n_select_bands=info["n_select_bands"],
        lambda_l1=cfg.lambda_l1,
        lambda_sam=cfg.lambda_sam,
        lambda_dc=cfg.lambda_dc,
        lambda_sgrad=cfg.lambda_sgrad,
        lambda_sdir=cfg.lambda_sdir,
        lambda_ns_l1=cfg.lambda_ns_l1,
        lambda_srf_region=cfg.lambda_srf_region,
        srf_weights=info["srf_weights"],
        degradation_operator=degradation,
    ).to(device)
    _ = (train_loader, val_loader, test_loader, criterion, calc_metrics, calc_hsi_msi_qnr, MetricAverager)

    # 4. Training / validation / evaluation loop (implement according to your method)
    # for epoch in range(cfg.epochs):
    #     ...

    # 5. Checkpoint saving
    # from utils import save_checkpoint
    # save_checkpoint(model, optimizer, epoch, best_metric, path, extra=vars(cfg))

    print("\nSkeleton ready. Implement your model and training loop in main.py or a new script.")


if __name__ == "__main__":
    main()
