import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio

from privacymodule import TargetProfile, heuristic_voice_obfuscation


def load_audio_or_fallback(audio_path: Optional[str], sample_rate: int = 16000):
    if audio_path and Path(audio_path).exists():
        arr, sr = sf.read(audio_path)
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            arr = arr.mean(axis=1)
        wav = torch.tensor(arr, dtype=torch.float32)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, sample_rate).squeeze(0)
        return wav, sample_rate

    t = torch.linspace(0, 4.0, int(sample_rate * 4.0))
    wav = 0.2 * torch.sin(2 * torch.pi * 180 * t) + 0.05 * torch.sin(2 * torch.pi * 360 * t)
    return wav, sample_rate


def _safe_asr_transcript(wav: torch.Tensor, sr: int) -> str:
    try:
        from transformers import pipeline  # type: ignore

        asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en")
        arr = wav.detach().cpu().numpy()
        out = asr({"raw": arr, "sampling_rate": sr})
        return str(out.get("text", "")).strip()
    except Exception:
        return "[ASR unavailable in this environment]"


def _token_overlap(a: str, b: str) -> float:
    a_set = set(a.lower().split())
    b_set = set(b.lower().split())
    if not a_set and not b_set:
        return 1.0
    if not a_set or not b_set:
        return 0.0
    return len(a_set & b_set) / max(1, len(a_set | b_set))


def main() -> None:
    parser = argparse.ArgumentParser(description="Privacy-preserving voice transformation demo.")
    parser.add_argument("--input_audio", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="examples")
    parser.add_argument("--target_gender", type=str, default="female")
    parser.add_argument("--target_age", type=str, default="young")
    parser.add_argument("--sample_rate", type=int, default=16000)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav, sr = load_audio_or_fallback(args.input_audio, sample_rate=args.sample_rate)
    transformed = heuristic_voice_obfuscation(
        wav,
        sample_rate=sr,
        target_profile=TargetProfile(gender=args.target_gender, age=args.target_age),
    )

    src_path = out_dir / "src.wav"
    tgt_path = out_dir / "transformed.wav"
    sf.write(str(src_path), wav.detach().cpu().numpy(), sr)
    sf.write(str(tgt_path), transformed.detach().cpu().numpy(), sr)

    src_text = _safe_asr_transcript(wav, sr)
    tgt_text = _safe_asr_transcript(transformed, sr)
    overlap = _token_overlap(src_text, tgt_text)

    result: Dict[str, object] = {
        "source_audio": str(src_path),
        "transformed_audio": str(tgt_path),
        "target_profile": {"gender": args.target_gender, "age": args.target_age},
        "source_transcript": src_text,
        "transformed_transcript": tgt_text,
        "linguistic_overlap": overlap,
    }

    (out_dir / "pp_demo_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
