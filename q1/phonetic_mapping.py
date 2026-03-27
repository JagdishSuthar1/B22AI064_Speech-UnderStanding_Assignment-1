from __future__ import annotations

import argparse
import json
import math
import os
import sys
import csv
import re
import unicodedata
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import numpy as np
import pandas as pd
import torch

from voiced_unvoiced import detect_voiced_unvoiced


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


HF_MODEL_ID = "facebook/wav2vec2-base-960h"

INDEPENDENT_VOWELS = set("अआइईउऊऋएऐओऔऑ")
VOWEL_SIGNS = set("ािीुूृेैोौंँःॅॉ")
NASALS = set("ङञणनमंँ")
APPROXIMANTS = set("यरलव")
VOICED_STOPS = set("गघजझडढदधबभ")
UNVOICED_STOPS = set("कखचछटठतथपफ")
FRICATIVES = set("शषसह")

LATIN_VOWELS = set("aeiou")
LATIN_NASALS = set("mn")
LATIN_APPROXIMANTS = set("lrwy")
LATIN_VOICED_OBSTRUENTS = set("bdgvzj")
LATIN_UNVOICED_OBSTRUENTS = set("ptkcfhqsx")


def devanagari_char_class(ch: str) -> str:
    if ch == " ":
        return "silence"
    if ch in INDEPENDENT_VOWELS or ch in VOWEL_SIGNS:
        return "vowel"
    if ch in NASALS:
        return "nasal"
    if ch in APPROXIMANTS:
        return "approximant"
    if ch in VOICED_STOPS:
        return "voiced_stop"
    if ch in UNVOICED_STOPS:
        return "unvoiced_stop"
    if ch in FRICATIVES:
        return "fricative"
    return "other"


def latin_char_class(ch: str) -> str:
    if ch == " ":
        return "silence"
    if not ch.isalpha():
        return "silence"
    letter = ch.lower()
    if letter in LATIN_VOWELS:
        return "vowel"
    if letter in LATIN_NASALS:
        return "nasal"
    if letter in LATIN_APPROXIMANTS:
        return "approximant"
    if letter in LATIN_VOICED_OBSTRUENTS:
        return "voiced_stop"
    if letter in LATIN_UNVOICED_OBSTRUENTS:
        return "unvoiced_stop"
    return "other"


def char_class(ch: str) -> str:
    if "\u0900" <= ch <= "\u097f":
        return devanagari_char_class(ch)
    return latin_char_class(ch)


def voice_state(phone_class: str) -> str:
    if phone_class in {"vowel", "nasal", "approximant", "voiced_stop"}:
        return "voiced"
    if phone_class in {"unvoiced_stop", "fricative"}:
        return "unvoiced"
    return "silence"


def collapse_segments(segments: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    if not segments:
        return []
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        if seg[key] == merged[-1][key]:
            merged[-1]["end_sec"] = seg["end_sec"]
            merged[-1]["text"] += seg["text"]
        else:
            merged.append(dict(seg))
    return merged


def boundary_rmse(reference: list[float], candidate: list[float]) -> float:
    if not reference or not candidate:
        return float("nan")
    squared = []
    for value in reference:
        best = min(abs(value - other) for other in candidate)
        squared.append(best * best)
    return float(math.sqrt(sum(squared) / len(squared)))


def heuristic_alignment(transcript: str, duration_sec: float) -> list[dict[str, object]]:
    chars = list(transcript)
    weights = []
    for ch in chars:
        if ch == " ":
            weights.append(1.4)
        elif ch.lower() in LATIN_VOWELS or ch in VOWEL_SIGNS:
            weights.append(0.7)
        else:
            weights.append(1.0)
    total_weight = max(sum(weights), 1e-8)
    current = 0.0
    segments = []
    for ch, weight in zip(chars, weights):
        step = duration_sec * weight / total_weight
        start = current
        end = min(duration_sec, current + step)
        phone_class = char_class(ch)
        segments.append(
            {
                "text": ch,
                "start_sec": start,
                "end_sec": end,
                "phone_class": phone_class,
                "voice_state": voice_state(phone_class),
            }
        )
        current = end
    if segments:
        segments[-1]["end_sec"] = duration_sec
    return segments


def ctc_forced_align(log_probs: np.ndarray, targets: list[int], blank_id: int) -> list[int]:
    ext_symbols = [blank_id]
    for token in targets:
        ext_symbols.extend([token, blank_id])
    state_count = len(ext_symbols)
    time_count = log_probs.shape[0]
    score = np.full((time_count, state_count), -np.inf, dtype=np.float32)
    back = np.full((time_count, state_count), -1, dtype=np.int32)

    score[0, 0] = log_probs[0, blank_id]
    if state_count > 1:
        score[0, 1] = log_probs[0, ext_symbols[1]]
    for t in range(1, time_count):
        for s in range(state_count):
            candidates = [(score[t - 1, s], s)]
            if s - 1 >= 0:
                candidates.append((score[t - 1, s - 1], s - 1))
            if (
                s - 2 >= 0
                and ext_symbols[s] != blank_id
                and ext_symbols[s] != ext_symbols[s - 2]
            ):
                candidates.append((score[t - 1, s - 2], s - 2))
            best_score, best_state = max(candidates, key=lambda item: item[0])
            score[t, s] = best_score + log_probs[t, ext_symbols[s]]
            back[t, s] = best_state

    last_state = state_count - 1
    if state_count > 1 and score[-1, state_count - 2] > score[-1, state_count - 1]:
        last_state = state_count - 2

    states = [last_state]
    for t in range(time_count - 1, 0, -1):
        states.append(int(back[t, states[-1]]))
    states.reverse()
    return states


def load_hf_resources(model_id: str, allow_download: bool):
    try:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    except Exception:
        return None, None, "heuristic_no_transformers"

    local_only = not allow_download
    try:
        processor = Wav2Vec2Processor.from_pretrained(model_id, local_files_only=local_only)
        model = Wav2Vec2ForCTC.from_pretrained(model_id, local_files_only=local_only)
    except Exception:
        return None, None, "heuristic_no_hf_model"
    return processor, model, "hf_ctc_alignment"


def try_hf_alignment(
    audio: np.ndarray,
    sample_rate: int,
    transcript: str,
    processor,
    model,
    unavailable_reason: str,
) -> tuple[list[dict[str, object]], str]:
    if processor is None or model is None:
        return heuristic_alignment(transcript, len(audio) / sample_rate), unavailable_reason

    delimiter = processor.tokenizer.word_delimiter_token or " "
    vocab = processor.tokenizer.get_vocab()
    prepared_chars = []
    for ch in transcript.upper():
        token_ch = delimiter if ch == " " else ch
        prepared_chars.append(token_ch if token_ch in vocab else delimiter)
    prepared_text = re.sub(rf"{re.escape(delimiter)}+", delimiter, "".join(prepared_chars)).strip(delimiter)
    if not prepared_text:
        return heuristic_alignment(transcript, len(audio) / sample_rate), "heuristic_empty_prepared_text"

    token_ids = processor.tokenizer(prepared_text, add_special_tokens=False).input_ids
    if not token_ids:
        return heuristic_alignment(transcript, len(audio) / sample_rate), "heuristic_empty_targets"
    if any(tok == processor.tokenizer.unk_token_id for tok in token_ids):
        return heuristic_alignment(transcript, len(audio) / sample_rate), "heuristic_contains_unk"

    with torch.no_grad():
        inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        logits = model(inputs.input_values).logits[0]
    log_probs = logits.log_softmax(dim=-1).cpu().numpy()
    alignment_states = ctc_forced_align(log_probs, token_ids, processor.tokenizer.pad_token_id)
    ext_symbols = [processor.tokenizer.pad_token_id]
    for token in token_ids:
        ext_symbols.extend([token, processor.tokenizer.pad_token_id])

    token_spans: list[dict[str, object]] = []
    step_sec = (len(audio) / sample_rate) / log_probs.shape[0]
    start_t = None
    current_symbol = None
    for t, state in enumerate(alignment_states):
        symbol = ext_symbols[state]
        if symbol == processor.tokenizer.pad_token_id:
            if current_symbol is not None and start_t is not None:
                token_spans.append(
                    {
                        "token_id": current_symbol,
                        "start_sec": start_t * step_sec,
                        "end_sec": t * step_sec,
                    }
                )
                current_symbol = None
                start_t = None
            continue
        if current_symbol != symbol:
            if current_symbol is not None and start_t is not None:
                token_spans.append(
                    {
                        "token_id": current_symbol,
                        "start_sec": start_t * step_sec,
                        "end_sec": t * step_sec,
                    }
                )
            current_symbol = symbol
            start_t = t
    if current_symbol is not None and start_t is not None:
        token_spans.append(
            {
                "token_id": current_symbol,
                "start_sec": start_t * step_sec,
                "end_sec": len(alignment_states) * step_sec,
            }
        )

    id_to_token = {idx: token for token, idx in vocab.items()}
    segments = []
    for span in token_spans:
        token = id_to_token.get(int(span["token_id"]), "")
        if token in {"<pad>", "<s>", "</s>", "<unk>", ""}:
            continue
        token_text = " " if token == delimiter else token.lower()
        for ch in token_text:
            phone_class = char_class(ch)
            segments.append(
                {
                    "text": ch,
                    "start_sec": float(span["start_sec"]),
                    "end_sec": float(span["end_sec"]),
                    "phone_class": phone_class,
                    "voice_state": voice_state(phone_class),
                }
            )
    if not segments:
        return heuristic_alignment(transcript, len(audio) / sample_rate), "heuristic_decode_empty"
    return segments, "hf_ctc_alignment"


def voice_boundaries_from_segments(segments: list[dict[str, object]]) -> list[float]:
    compact = collapse_segments(segments, key="voice_state")
    boundaries = []
    for prev, curr in zip(compact, compact[1:]):
        if prev["voice_state"] != curr["voice_state"]:
            boundaries.append(float(curr["start_sec"]))
    return boundaries


def plot_alignment(
    clip_path: str,
    signal: np.ndarray,
    sample_rate: int,
    segments: list[dict[str, object]],
    detector_boundaries: list[float],
    output_path: Path,
) -> None:
    time_axis = np.arange(signal.size) / sample_rate
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), constrained_layout=True, sharex=True)
    axes[0].plot(time_axis, signal, color="#1d3557", linewidth=0.8)
    axes[0].set_title(f"Phonetic Mapping and Boundaries: {clip_path}")
    axes[0].set_ylabel("Amplitude")

    color_map = {
        "voiced": "#2a9d8f",
        "unvoiced": "#e76f51",
        "silence": "#adb5bd",
    }
    for segment in collapse_segments(segments, key="voice_state"):
        axes[1].axvspan(segment["start_sec"], segment["end_sec"], color=color_map[segment["voice_state"]], alpha=0.45)
        center = 0.5 * (segment["start_sec"] + segment["end_sec"])
        axes[1].text(center, 0.5, segment["voice_state"], ha="center", va="center", fontsize=8)
    for value in detector_boundaries:
        axes[1].axvline(value, color="#6a4c93", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].set_yticks([])
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Voice-state segments with voiced/unvoiced detector boundaries")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def analyze_record(record: dict[str, str], processor, model, unavailable_reason: str, output_dir: Path) -> dict[str, object]:
    signal, sample_rate = load_audio(record["clip_path"])
    transcript = normalize_text(record["transcript"])
    segments, method = try_hf_alignment(signal, sample_rate, transcript, processor, model, unavailable_reason)
    vu = detect_voiced_unvoiced(signal, sample_rate)
    phonetic_boundaries = voice_boundaries_from_segments(segments)
    detector_boundaries = [float(x) for x in vu["boundaries"]]
    rmse = boundary_rmse(detector_boundaries, phonetic_boundaries)

    plot_path = output_dir / f"alignment_{Path(record['clip_path']).stem}.png"
    plot_alignment(record["clip_path"], signal, sample_rate, segments, detector_boundaries, plot_path)

    return {
        "clip_path": record["clip_path"],
        "transcript": transcript,
        "alignment_method": method,
        "phonetic_boundaries_sec": phonetic_boundaries,
        "detector_boundaries_sec": detector_boundaries,
        "rmse_sec": rmse,
        "plot_path": str(plot_path),
    }


def run(output_dir: Path | None = None, allow_download: bool = False) -> dict[str, object]:
    output_dir = ensure_dir(output_dir or (ARTIFACTS_DIR / "phonetic_mapping"))
    manifest = load_manifest()
    processor, model, unavailable_reason = load_hf_resources(HF_MODEL_ID, allow_download=allow_download)
    rows = [analyze_record(record, processor, model, unavailable_reason, output_dir=output_dir) for record in manifest]
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "rmse_table.csv", index=False, encoding="utf-8")
    summary = {
        "model_id": HF_MODEL_ID,
        "allow_download": allow_download,
        "rmse_mean_sec": float(np.nanmean(df["rmse_sec"].to_numpy(dtype=float))),
        "results": rows,
    }
    with (output_dir / "phonetic_mapping_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phonetic mapping and forced alignment analysis for Q1.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "phonetic_mapping")
    parser.add_argument("--download-model", action="store_true", help="Allow Hugging Face model download if it is not cached.")
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    summary = run(args.output_dir, allow_download=args.download_model)
    print(json.dumps({"rmse_mean_sec": summary["rmse_mean_sec"], "output_dir": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
