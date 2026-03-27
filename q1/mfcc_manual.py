from __future__ import annotations

import argparse
import json
import os
import sys
import csv
import math
import re
import unicodedata
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = ROOT / "q1_manifest.csv"
ARTIFACTS_DIR = ROOT / "artifacts" / "q1"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u200c", " ").replace("\u200d", " ")
    text = text.replace("\u0964", " ").replace("|", " ")
    text = text.lower()
    chars = []
    for ch in text:
        if ch == " " or ch.isalnum() or "\u0900" <= ch <= "\u097f":
            chars.append(ch)
        else:
            chars.append(" ")
    return re.sub(r"\s+", " ", "".join(chars)).strip()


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


def pre_emphasis(signal: np.ndarray, coefficient: float = 0.97) -> np.ndarray:
    if signal.size == 0:
        return signal
    return np.concatenate([signal[:1], signal[1:] - coefficient * signal[:-1]])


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


def hz_to_mel(freq_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + freq_hz / 700.0)


def mel_to_hz(freq_mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (freq_mel / 2595.0) - 1.0)


def dct_type_2(matrix: np.ndarray, num_ceps: int) -> np.ndarray:
    count = matrix.shape[1]
    basis = np.empty((num_ceps, count), dtype=np.float32)
    scale = math.pi / count
    norm0 = math.sqrt(1.0 / count)
    norm = math.sqrt(2.0 / count)
    for k in range(num_ceps):
        weight = norm0 if k == 0 else norm
        for n in range(count):
            basis[k, n] = weight * math.cos((n + 0.5) * k * scale)
    return matrix @ basis.T


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    mel_points = np.linspace(hz_to_mel(np.array([fmin]))[0], hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for index in range(1, n_mels + 1):
        left, center, right = fft_bins[index - 1], fft_bins[index], fft_bins[index + 1]
        center = max(center, left + 1)
        right = max(right, center + 1)
        bank[index - 1, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        bank[index - 1, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)
    return bank


def manual_mfcc(
    signal: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    n_fft: int = 512,
    n_mels: int = 26,
    num_ceps: int = 13,
    pre_emphasis_coeff: float = 0.97,
    lifter: int = 22,
) -> dict[str, np.ndarray]:
    emphasized = pre_emphasis(signal, pre_emphasis_coeff)
    frame_length = int(sample_rate * frame_ms / 1000.0)
    hop_length = int(sample_rate * hop_ms / 1000.0)
    frames = frame_signal(emphasized, frame_length=frame_length, hop_length=hop_length)
    window = np.hamming(frame_length).astype(np.float32)
    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    power = (np.abs(spectrum) ** 2) / n_fft
    filters = mel_filterbank(sample_rate, n_fft, n_mels, fmin=0.0, fmax=sample_rate / 2.0)
    mel_energy = np.maximum(power @ filters.T, 1e-10)
    log_mel = np.log(mel_energy)
    mfcc = dct_type_2(log_mel, num_ceps)
    if lifter > 0:
        lift = 1.0 + 0.5 * lifter * np.sin(np.pi * np.arange(num_ceps) / lifter)
        mfcc *= lift[None, :]
    cepstrum = np.fft.irfft(np.log(np.maximum(np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)), 1e-10)), axis=1)
    return {
        "emphasized": emphasized,
        "frames": frames,
        "power": power,
        "log_mel": log_mel,
        "mfcc": mfcc,
        "cepstrum": cepstrum[:, :num_ceps],
        "frame_length": np.array([frame_length]),
        "hop_length": np.array([hop_length]),
    }


def plot_reference_sample(record: dict[str, str], output_dir: Path) -> dict[str, object]:
    signal, sample_rate = load_audio(record["clip_path"])
    features = manual_mfcc(signal, sample_rate)
    time_axis = np.arange(signal.size) / sample_rate

    figure, axes = plt.subplots(4, 1, figsize=(11, 11), constrained_layout=True)
    axes[0].plot(time_axis, signal, color="#0a4f70", linewidth=0.9)
    axes[0].set_title(f"Waveform: {record['clip_path']}")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    axes[1].imshow(features["power"].T, origin="lower", aspect="auto", cmap="magma")
    axes[1].set_title("Power Spectrum")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("FFT Bin")

    axes[2].imshow(features["log_mel"].T, origin="lower", aspect="auto", cmap="viridis")
    axes[2].set_title("Manual Log-Mel Filterbank Energies")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Mel Band")

    axes[3].imshow(features["mfcc"].T, origin="lower", aspect="auto", cmap="coolwarm")
    axes[3].set_title("Handcrafted MFCC Coefficients")
    axes[3].set_xlabel("Frame")
    axes[3].set_ylabel("Cepstral Index")

    plot_path = output_dir / "mfcc_reference.png"
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)

    summary = {
        "clip_path": record["clip_path"],
        "transcript": normalize_text(record["transcript"]),
        "sample_rate": sample_rate,
        "num_frames": int(features["mfcc"].shape[0]),
        "num_coeffs": int(features["mfcc"].shape[1]),
        "mean_c0": float(features["mfcc"][:, 0].mean()),
        "mean_abs_ceps": float(np.mean(np.abs(features["cepstrum"]))),
        "plot_path": str(plot_path),
    }
    return summary


def run(output_dir: Path | None = None) -> dict[str, object]:
    output_dir = ensure_dir(output_dir or (ARTIFACTS_DIR / "mfcc"))
    records = load_manifest()
    summaries = [plot_reference_sample(record, output_dir) for record in records[:2]]
    payload = {
        "method": "manual_mfcc",
        "reference_count": len(summaries),
        "references": summaries,
        "hyperparameters": {
            "frame_ms": 25.0,
            "hop_ms": 10.0,
            "n_fft": 512,
            "n_mels": 26,
            "num_ceps": 13,
            "pre_emphasis": 0.97,
            "lifter": 22,
        },
    }
    with (output_dir / "mfcc_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Handcrafted MFCC and cepstrum engine for Q1.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "mfcc")
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    summary = run(args.output_dir)
    print(json.dumps({"reference_count": summary["reference_count"], "output_dir": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
