import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _load_wavs(folder: Path, sample_rate: int) -> List[torch.Tensor]:
    wavs = []
    for p in sorted(folder.glob("*.wav")):
        arr, sr = sf.read(str(p))
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            arr = arr.mean(axis=1)
        wav = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
        wavs.append(wav.mean(dim=0))
    return wavs


def _embed(wavs: List[torch.Tensor], sample_rate: int) -> np.ndarray:
    mels = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_mels=64)
    feats = []
    for wav in wavs:
        mel = torch.log(torch.clamp(mels(wav.unsqueeze(0)), min=1e-5))
        pooled = mel.mean(dim=-1).squeeze(0)
        feats.append(pooled.detach().cpu().numpy())
    return np.stack(feats, axis=0)


def _sqrtm_psd(a: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(a)
    eigvals = np.clip(eigvals, 0.0, None)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    cov_x = np.cov(x, rowvar=False)
    cov_y = np.cov(y, rowvar=False)

    diff = mu_x - mu_y
    covmean = _sqrtm_psd(cov_x @ cov_y)
    fad = diff @ diff + np.trace(cov_x + cov_y - 2.0 * covmean)
    return float(np.real(fad))


def main() -> None:
    parser = argparse.ArgumentParser(description="FAD proxy using mel-stat embeddings.")
    parser.add_argument("--ref_dir", type=str, required=True)
    parser.add_argument("--eval_dir", type=str, required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--out_json", type=str, default="outputs/fad_proxy.json")
    args = parser.parse_args()

    ref = _load_wavs(Path(args.ref_dir), args.sample_rate)
    eva = _load_wavs(Path(args.eval_dir), args.sample_rate)
    if len(ref) < 2 or len(eva) < 2:
        raise ValueError("Need at least 2 wav files in each folder for covariance estimate.")

    ref_emb = _embed(ref, args.sample_rate)
    eva_emb = _embed(eva, args.sample_rate)
    score = frechet_distance(ref_emb, eva_emb)

    result = {
        "metric": "FAD_proxy",
        "lower_is_better": True,
        "score": score,
        "n_ref": len(ref),
        "n_eval": len(eva),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
