from __future__ import annotations

import argparse
import json
import os
import sys
import csv
import math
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


def frame_signal(signal: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if signal.size < frame_length:
        pad_width = frame_length - signal.size
    else:
        frame_count = 1 + math.ceil((signal.size - frame_length) / hop_length)
        pad_width = max(0, (frame_count - 1) * hop_length + frame_length - signal.size)
    padded = np.pad(signal, (0, pad_width), mode="constant")
    frame_count = 1 + (padded.size - frame_length) // hop_length
    shape = (frame_count, frame_length)
    strides = (hop_length * padded.strides[0], padded.strides[0])
    return np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides).copy()


def short_time_energy(frames: np.ndarray) -> np.ndarray:
    return np.mean(frames * frames, axis=1)


def frame_cepstrum(frames: np.ndarray, n_fft: int) -> np.ndarray:
    window = np.hamming(frames.shape[1]).astype(np.float32)
    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    log_mag = np.log(np.maximum(np.abs(spectrum), 1e-10))
    return np.fft.irfft(log_mag, n=n_fft, axis=1)


def smooth_labels(labels: np.ndarray, width: int = 5) -> np.ndarray:
    if width <= 1:
        return labels
    kernel = np.ones(width, dtype=np.float32) / width
    smoothed = np.convolve(labels.astype(np.float32), kernel, mode="same")
    return (smoothed >= 0.5).astype(np.int32)


def detect_voiced_unvoiced(
    signal: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> dict[str, np.ndarray]:
    frame_length = int(sample_rate * frame_ms / 1000.0)
    hop_length = int(sample_rate * hop_ms / 1000.0)
    frames = frame_signal(signal, frame_length=frame_length, hop_length=hop_length)

    n_fft = 1
    while n_fft < frame_length:
        n_fft *= 2
    cep = frame_cepstrum(frames, n_fft=n_fft)

    low_q_limit = max(4, int(sample_rate * 0.0018))
    high_q_start = int(sample_rate * 0.0025)
    high_q_end = min(int(sample_rate * 0.0160), cep.shape[1])
    if high_q_end <= high_q_start:
        high_q_start = min(high_q_start, cep.shape[1] - 2)
        high_q_end = min(cep.shape[1], high_q_start + 2)

    low_region = np.abs(cep[:, 1:low_q_limit])
    high_region = np.abs(cep[:, high_q_start:high_q_end])
    low_q_strength = np.mean(low_region, axis=1)
    high_q_strength = np.max(high_region, axis=1)
    periodic_ratio = high_q_strength / np.maximum(low_q_strength, 1e-10)

    energy = short_time_energy(frames)
    energy_norm = energy / max(float(np.percentile(energy, 95)), 1e-8)
    low_q_norm = low_q_strength / max(float(np.percentile(low_q_strength, 95)), 1e-8)
    high_q_norm = high_q_strength / max(float(np.percentile(high_q_strength, 95)), 1e-8)
    periodic_norm = periodic_ratio / max(float(np.percentile(periodic_ratio, 95)), 1e-8)

    low_gate = float(np.median(low_q_norm) + 0.08)
    high_gate = float(np.median(high_q_norm) + 0.05)
    ratio_gate = float(np.median(periodic_norm) + 0.03)
    energy_gate = float(np.median(energy_norm) + 0.05)
    raw = (
        (low_q_norm >= low_gate)
        & (high_q_norm >= high_gate)
        & (periodic_norm >= ratio_gate)
        & (energy_norm >= energy_gate)
    )
    labels = smooth_labels(raw.astype(np.int32), width=7)
    frame_times = (np.arange(labels.size) * hop_length + frame_length / 2.0) / sample_rate
    boundary_mask = np.diff(labels, prepend=labels[0]) != 0
    boundaries = frame_times[boundary_mask]
    return {
        "frame_times": frame_times,
        "energy": energy_norm,
        "low_q": low_q_norm,
        "high_q": high_q_norm,
        "periodic": periodic_norm,
        "labels": labels,
        "boundaries": boundaries,
        "frame_length": np.array([frame_length]),
        "hop_length": np.array([hop_length]),
    }


def plot_detection(record: dict[str, str], output_dir: Path) -> dict[str, object]:
    signal, sample_rate = load_audio(record["clip_path"])
    analysis = detect_voiced_unvoiced(signal, sample_rate)
    time_axis = np.arange(signal.size) / sample_rate
    voiced_mask = np.interp(time_axis, analysis["frame_times"], analysis["labels"], left=0.0, right=0.0)

    figure, axes = plt.subplots(3, 1, figsize=(11, 8.5), constrained_layout=True, sharex=True)
    axes[0].plot(time_axis, signal, color="#264653", linewidth=0.8)
    axes[0].fill_between(time_axis, signal.min(), signal.max(), where=voiced_mask > 0.5, color="#2a9d8f", alpha=0.22)
    axes[0].set_title(f"Voiced / Unvoiced Segmentation: {record['clip_path']}")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(analysis["frame_times"], analysis["energy"], color="#e76f51", label="Normalized Energy")
    axes[1].plot(analysis["frame_times"], analysis["low_q"], color="#3a86ff", label="Low-Quefrency Strength")
    axes[1].plot(analysis["frame_times"], analysis["high_q"], color="#2a9d8f", label="High-Quefrency Strength")
    axes[1].plot(analysis["frame_times"], analysis["periodic"], color="#6a4c93", label="Periodic Ratio")
    axes[1].legend(loc="upper right")
    axes[1].set_ylabel("Normalized Value")

    axes[2].step(analysis["frame_times"], analysis["labels"], where="mid", color="#6a4c93", linewidth=1.6)
    for boundary in analysis["boundaries"]:
        axes[2].axvline(boundary, color="#d00000", alpha=0.25, linewidth=0.9)
    axes[2].set_ylabel("Voiced=1")
    axes[2].set_xlabel("Time (s)")

    plot_path = output_dir / f"boundary_{Path(record['clip_path']).stem}.png"
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)

    return {
        "clip_path": record["clip_path"],
        "transcript": record["transcript"],
        "boundary_count": int(analysis["boundaries"].size),
        "boundaries_sec": [float(x) for x in analysis["boundaries"]],
        "plot_path": str(plot_path),
    }


def run(output_dir: Path | None = None) -> dict[str, object]:
    output_dir = ensure_dir(output_dir or (ARTIFACTS_DIR / "voiced_unvoiced"))
    manifest = load_manifest()
    rows = [plot_detection(record, output_dir) for record in manifest]
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "boundaries.csv", index=False, encoding="utf-8")
    summary = {
        "file_count": len(rows),
        "results": rows,
    }
    with (output_dir / "voiced_unvoiced_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Voiced/unvoiced boundary detection for Q1.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "voiced_unvoiced")
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    summary = run(args.output_dir)
    print(json.dumps({"file_count": summary["file_count"], "output_dir": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
