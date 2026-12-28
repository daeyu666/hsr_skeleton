"""Precompute and save sensor SRF projection weight matrices."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from srf_utils import (
    EO1_ALI_8_BANDS,
    IKONOS_4_BANDS,
    NIKON_D700_3_BANDS,
    S2A_NATIVE10_4_BANDS,
    WV2_ALL_8_BANDS,
    WV2_VISIBLE_5_BANDS,
    WV2_VISIBLE_6_BANDS,
    build_srf_weights,
    load_hsi_wavelengths,
    sensor_protocol,
)

BAND_SET_MAP = {
    "ikonos4": (IKONOS_4_BANDS, "./data/srf/ikonos_relative_spectral_response.csv"),
    "wv2_visible5": (WV2_VISIBLE_5_BANDS, "./data/srf/wv2_relative_spectral_response_data_for_i.atcorr.csv"),
    "wv2_visible6": (WV2_VISIBLE_6_BANDS, "./data/srf/wv2_relative_spectral_response_data_for_i.atcorr.csv"),
    "wv2_all8": (WV2_ALL_8_BANDS, "./data/srf/wv2_relative_spectral_response_data_for_i.atcorr.csv"),
    "nikon_d700": (NIKON_D700_3_BANDS, "./data/srf/nikon_d700_relative_spectral_response.csv"),
    "eo1_ali8": (EO1_ALI_8_BANDS, "./data/srf/eo1_ali_8band_relative_spectral_response.csv"),
    "s2a_native10_4": (S2A_NATIVE10_4_BANDS, "./data/srf/sentinel2a_srf_v4_B2_B3_B4_B8.csv"),
}

AUTO_PROFILE_MAP = {
    "PaviaU": "ikonos4",
    "Houston13": "wv2_all8",
    "Chikusei": "wv2_all8",
    "CAVE": "nikon_d700",
    "Botswana": "eo1_ali8",
    "Augsburg": "s2a_native10_4",
}


def summarize_srf_weights(weights, band_names, wavelengths):
    rows = []
    for i, band in enumerate(band_names):
        weight = weights[i]
        peak_idx = int(np.argmax(weight))
        peak_wavelength = float(wavelengths[peak_idx])
        max_weight = float(weight.max())
        active_mask = weight > max_weight * 0.01
        if np.any(active_mask):
            active_min = float(wavelengths[active_mask].min())
            active_max = float(wavelengths[active_mask].max())
            active_count = int(active_mask.sum())
        else:
            active_min = active_max = peak_wavelength
            active_count = 1
        rows.append({
            "band": band,
            "peak_wavelength_nm": peak_wavelength,
            "active_min_nm": active_min,
            "active_max_nm": active_max,
            "active_band_count": active_count,
            "max_weight": max_weight,
            "weight_sum": float(weight.sum()),
        })
    return rows


def save_weight_table(save_path, weights, band_names, wavelengths):
    table = {"wavelength_nm": wavelengths.astype(np.float32)}
    for i, band in enumerate(band_names):
        safe_name = (
            band.replace("WV2 ", "")
            .replace("IKONOS ", "")
            .replace("Nikon ", "")
            .replace("ALI ", "")
            .replace("S2A ", "")
            .replace(" ", "_")
            .replace("-", "_")
        )
        table[safe_name] = weights[i].astype(np.float32)
    pd.DataFrame(table).to_csv(save_path, index=False)


def resolve_sensor_spec(args, dataset_name):
    requested = args.band_set
    if requested == "auto":
        protocol = sensor_protocol(dataset_name)
        resolved = AUTO_PROFILE_MAP[dataset_name]
        selected_bands = protocol["bands"]
        srf_path = args.srf_path or protocol["srf_path"]
        wavelength_path = args.wavelength_path or protocol["wavelength_path"]
    else:
        resolved = requested
        selected_bands, default_srf_path = BAND_SET_MAP[resolved]
        srf_path = args.srf_path or default_srf_path
        wavelength_path = args.wavelength_path or os.path.join(
            args.wavelength_root, f"{dataset_name}.txt"
        )
    if not wavelength_path:
        raise ValueError(
            f"Dataset {dataset_name} requires --wavelength_path when no static wavelength file exists."
        )
    return resolved, selected_bands, srf_path, wavelength_path


def prepare_one_dataset(args, dataset_name):
    resolved_band_set, selected_bands, srf_path, wavelength_path = resolve_sensor_spec(
        args, dataset_name
    )
    if not os.path.exists(wavelength_path):
        raise FileNotFoundError(
            f"Cannot find wavelength file for {dataset_name}: {wavelength_path}"
        )

    wavelengths = np.loadtxt(wavelength_path).astype(np.float32).reshape(-1)
    if wavelengths.max() < 10:
        wavelengths = wavelengths * 1000.0
    wavelengths = load_hsi_wavelengths(wavelength_path, len(wavelengths))

    weights, band_names = build_srf_weights(
        srf_path=srf_path,
        hsi_wavelengths=wavelengths,
        selected_bands=selected_bands,
        interp_kind=args.interp,
        normalize=True,
    )

    os.makedirs(args.output_root, exist_ok=True)
    prefix = f"{dataset_name}_{resolved_band_set}"
    npy_path = os.path.join(args.output_root, f"{prefix}_weights.npy")
    csv_path = os.path.join(args.output_root, f"{prefix}_weights.csv")
    summary_csv_path = os.path.join(args.output_root, f"{prefix}_summary.csv")
    meta_path = os.path.join(args.output_root, f"{prefix}_meta.json")

    np.save(npy_path, weights.astype(np.float32))
    save_weight_table(csv_path, weights, band_names, wavelengths)
    summary_rows = summarize_srf_weights(weights, band_names, wavelengths)
    pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)

    meta = {
        "dataset": dataset_name,
        "n_bands": int(len(wavelengths)),
        "wavelength_min_nm": float(wavelengths.min()),
        "wavelength_max_nm": float(wavelengths.max()),
        "band_set_requested": args.band_set,
        "band_set": resolved_band_set,
        "srf_path": srf_path,
        "wavelength_path": wavelength_path,
        "selected_bands": band_names,
        "weights_shape": list(weights.shape),
        "weights_npy": npy_path,
        "weights_csv": csv_path,
        "summary_csv": summary_csv_path,
        "normalize": True,
        "interp": args.interp,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[{dataset_name}] profile={resolved_band_set} weights={weights.shape} -> {npy_path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Precompute SRF weight matrices.")
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["PaviaU", "Houston13", "Chikusei", "CAVE", "Botswana"],
    )
    parser.add_argument("--srf_path", type=str, default="")
    parser.add_argument("--wavelength_root", type=str, default="./data/wavelengths")
    parser.add_argument("--wavelength_path", type=str, default="")
    parser.add_argument("--output_root", type=str, default="./data/srf_weights")
    parser.add_argument(
        "--band_set",
        type=str,
        default="auto",
        choices=["auto", *BAND_SET_MAP.keys()],
    )
    parser.add_argument("--interp", type=str, default="pchip", choices=["pchip", "linear"])
    args = parser.parse_args()

    if args.wavelength_path and len(args.datasets) != 1:
        raise ValueError("--wavelength_path can only be used with one dataset")

    all_meta = [prepare_one_dataset(args, name) for name in args.datasets]
    all_meta_path = os.path.join(args.output_root, f"all_{args.band_set}_meta.json")
    with open(all_meta_path, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)
    print(f"All metadata saved to: {all_meta_path}")


if __name__ == "__main__":
    main()
