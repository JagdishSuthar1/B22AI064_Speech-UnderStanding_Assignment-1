import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _audio_quality_features(wav: torch.Tensor) -> Dict[str, float]:
    wav = wav.flatten()
    peak = float(torch.clamp(wav.abs().max(), min=1e-8))
    rms = float(torch.sqrt(torch.mean(wav**2) + 1e-10))

    clipping_ratio = float((wav.abs() > 0.99).float().mean())

    spec = torch.stft(wav, n_fft=512, hop_length=160, return_complex=True)
    mag = torch.abs(spec) + 1e-8
    flatness = torch.exp(torch.mean(torch.log(mag))) / torch.mean(mag)
    flatness = float(torch.clamp(flatness, 0.0, 1.0))

    # A simple SNR-like proxy assuming stationary low-amplitude tail as noise.
    sorted_abs, _ = torch.sort(wav.abs())
    noise_floor = float(sorted_abs[: max(1, len(sorted_abs) // 10)].mean() + 1e-8)
    snr_proxy = float(20.0 * np.log10(max(rms, 1e-8) / noise_floor))

    return {
        "rms": rms,
        "peak": peak,
        "clipping_ratio": clipping_ratio,
        "spectral_flatness": flatness,
        "snr_proxy_db": snr_proxy,
    }


def _score(feat: Dict[str, float]) -> float:
    score = 5.0
    score -= min(1.5, feat["clipping_ratio"] * 20.0)
    score -= min(1.0, abs(feat["spectral_flatness"] - 0.25) * 2.5)
    if feat["snr_proxy_db"] < 15:
        score -= min(1.5, (15 - feat["snr_proxy_db"]) / 10)
    score = max(1.0, min(5.0, score))
    return float(score)


def main() -> None:
    parser = argparse.ArgumentParser(description="DNSMOS proxy based on signal quality features.")
    parser.add_argument("--audio_dir", type=str, required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--out_json", type=str, default="outputs/dnsmos_proxy.json")
    args = parser.parse_args()

    scores: List[float] = []
    details = {}

    for wav_path in sorted(Path(args.audio_dir).glob("*.wav")):
        arr, sr = sf.read(str(wav_path))
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            arr = arr.mean(axis=1)
        wav = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
        if sr != args.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, args.sample_rate)
        mono = wav.mean(dim=0)
        feat = _audio_quality_features(mono)
        mos = _score(feat)
        scores.append(mos)
        details[wav_path.name] = {"mos_proxy": mos, **feat}

    if not scores:
        raise ValueError("No wav files found in audio_dir")

    result = {
        "metric": "DNSMOS_proxy",
        "higher_is_better": True,
        "mean_mos_proxy": float(np.mean(scores)),
        "std_mos_proxy": float(np.std(scores)),
        "n_files": len(scores),
        "details": details,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
