from __future__ import annotations

import argparse
import json
import os
import csv
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = ROOT / "q1_manifest.csv"
ARTIFACTS_DIR = ROOT / "artifacts" / "q1"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_manifest() -> list[dict[str, str]]:
    rows = []
    with MANIFEST_PATH.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            item = dict(row)
            item["duration_sec"] = float(item["duration_sec"])
            rows.append(item)
    return rows


def load_audio(relative_path: str, sample_rate: int = 16_000) -> tuple[np.ndarray, int]:
    audio_path = DATA_DIR / "clips" / relative_path
    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True, res_type="soxr_mq")
    return audio.astype(np.float32, copy=False), sr


WINDOWS = {
    "rectangular": lambda n: np.ones(n, dtype=np.float32),
    "hann": lambda n: np.hanning(n).astype(np.float32),
    "hamming": lambda n: np.hamming(n).astype(np.float32),
}


def db(value: np.ndarray | float, floor: float = 1e-12) -> np.ndarray | float:
    return 10.0 * np.log10(np.maximum(value, floor))


def spectral_leakage_table(n_fft: int = 1024, sample_rate: int = 16_000) -> pd.DataFrame:
    frequency_hz = 440.5
    time_axis = np.arange(n_fft, dtype=np.float32) / sample_rate
    tone = np.sin(2.0 * np.pi * frequency_hz * time_axis).astype(np.float32)
    rows: list[dict[str, float]] = []
    for name, window_fn in WINDOWS.items():
        window = window_fn(n_fft)
        spectrum = np.fft.rfft(tone * window, n=n_fft)
        power = np.abs(spectrum) ** 2
        peak_bin = int(np.argmax(power))
        guard = 3
        mask = np.ones_like(power, dtype=bool)
        mask[max(0, peak_bin - guard) : peak_bin + guard + 1] = False
        sidelobe_power = float(power[mask].sum())
        mainlobe_power = float(power[~mask].sum())
        rows.append(
            {
                "window": name,
                "peak_bin": peak_bin,
                "mainlobe_power_db": float(db(mainlobe_power)),
                "sidelobe_power_db": float(db(sidelobe_power)),
                "leakage_ratio_db": float(db(sidelobe_power / max(mainlobe_power, 1e-12))),
            }
        )
    return pd.DataFrame(rows).sort_values("leakage_ratio_db")


def measured_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    residual = noisy - clean
    return float(db(np.mean(clean**2) / max(np.mean(residual**2), 1e-12)))


def noise_analysis(record: dict[str, str], target_snrs: tuple[int, ...] = (20, 10, 0)) -> pd.DataFrame:
    clean, _ = load_audio(record["clip_path"])
    rng = np.random.default_rng(7)
    rows = []
    clean_power = np.mean(clean**2)
    for target in target_snrs:
        noise = rng.standard_normal(clean.shape, dtype=np.float32)
        noise_power = np.mean(noise**2)
        scale = np.sqrt(clean_power / (noise_power * (10.0 ** (target / 10.0))))
        noisy = clean + noise * scale
        rows.append(
            {
                "clip_path": record["clip_path"],
                "target_snr_db": target,
                "measured_snr_db": measured_snr(clean, noisy),
                "noisy_rms": float(np.sqrt(np.mean(noisy**2))),
            }
        )
    return pd.DataFrame(rows)


def make_plots(leakage_df: pd.DataFrame, snr_df: pd.DataFrame, output_dir: Path) -> dict[str, str]:
    fig1, ax1 = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax1.bar(leakage_df["window"], leakage_df["leakage_ratio_db"], color=["#bc4749", "#6a994e", "#386641"])
    ax1.set_title("Spectral Leakage Comparison")
    ax1.set_ylabel("Sidelobe / Mainlobe (dB)")
    ax1.set_xlabel("Window")
    ax1.grid(axis="y", alpha=0.25)
    leakage_plot = output_dir / "leakage_comparison.png"
    fig1.savefig(leakage_plot, dpi=180)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax2.plot(snr_df["target_snr_db"], snr_df["measured_snr_db"], marker="o", color="#003049", linewidth=2)
    ax2.plot(snr_df["target_snr_db"], snr_df["target_snr_db"], linestyle="--", color="#d62828", linewidth=1.2)
    ax2.set_title("Target vs Measured SNR")
    ax2.set_xlabel("Target SNR (dB)")
    ax2.set_ylabel("Measured SNR (dB)")
    ax2.grid(alpha=0.25)
    snr_plot = output_dir / "snr_comparison.png"
    fig2.savefig(snr_plot, dpi=180)
    plt.close(fig2)

    return {"leakage_plot": str(leakage_plot), "snr_plot": str(snr_plot)}


def run(output_dir: Path | None = None) -> dict[str, object]:
    output_dir = ensure_dir(output_dir or (ARTIFACTS_DIR / "leakage_snr"))
    leakage_df = spectral_leakage_table()
    manifest = load_manifest()
    snr_df = noise_analysis(manifest[0])
    leakage_df.to_csv(output_dir / "leakage_table.csv", index=False, encoding="utf-8")
    snr_df.to_csv(output_dir / "snr_table.csv", index=False, encoding="utf-8")
    plots = make_plots(leakage_df, snr_df, output_dir)
    summary = {
        "reference_clip": manifest[0]["clip_path"],
        "leakage_table": leakage_df.to_dict(orient="records"),
        "snr_table": snr_df.round(4).to_dict(orient="records"),
        **plots,
    }
    with (output_dir / "leakage_snr_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spectral leakage and SNR analysis for Q1.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "leakage_snr")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
