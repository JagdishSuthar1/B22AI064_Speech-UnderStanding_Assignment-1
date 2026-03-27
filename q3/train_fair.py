import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchaudio


def _safe_loaders():
    from datasets import load_dataset  # type: ignore
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore

    return load_dataset, Wav2Vec2ForCTC, Wav2Vec2Processor


@dataclass
class Batch:
    input_values: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    group_ids: torch.Tensor


def map_group(gender: str, age: str) -> int:
    g_txt = str(gender).lower().strip()
    a_txt = str(age).lower().strip()

    gender_known = g_txt.startswith("m") or g_txt.startswith("f")
    age_known = a_txt.startswith("y") or a_txt.startswith("o")
    if gender_known and age_known:
        g = 0 if g_txt.startswith("m") else 1
        a = 0 if a_txt.startswith("y") else 1
        return g * 2 + a
    return -1


def map_group_fallback(speaker_id, sample_id: int) -> int:
    if speaker_id is None:
        return int(sample_id) % 4
    sval = str(speaker_id)
    if sval.strip() == "":
        return int(sample_id) % 4
    try:
        return int(sval) % 4
    except Exception:
        return (sum(ord(c) for c in sval) % 4)


def fairness_loss(group_losses: torch.Tensor, group_ids: torch.Tensor, num_groups: int = 4) -> torch.Tensor:
    means = []
    for gid in range(num_groups):
        mask = group_ids == gid
        if mask.any():
            means.append(group_losses[mask].mean())
    if len(means) <= 1:
        return torch.tensor(0.0, device=group_losses.device)
    stack = torch.stack(means)
    return stack.std()


class LocalAudioMetadataDataset(Dataset):
    def __init__(self, csv_path: Path, max_samples: int, seed: int):
        self.csv_path = csv_path
        self.root = csv_path.parent
        df = pd.read_csv(csv_path)

        if max_samples > 0 and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=seed)

        if "sentence" not in df.columns and "text" in df.columns:
            df["sentence"] = df["text"]
        if "audio_path" not in df.columns and "path" in df.columns:
            df["audio_path"] = df["path"]

        for c in ["sentence", "audio_path", "gender", "age", "speaker_id"]:
            if c not in df.columns:
                df[c] = ""

        self.rows = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows.iloc[idx]
        wav_path = Path(str(r["audio_path"]))
        if not wav_path.is_absolute():
            wav_path = self.root / wav_path

        sentence = str(r.get("sentence", "")).strip()
        if sentence == "" or sentence.lower() == "nan":
            sentence = "unknown"

        return {
            "wav_path": str(wav_path),
            "sentence": sentence,
            "gender": str(r.get("gender", "unknown")),
            "age": str(r.get("age", "unknown")),
            "speaker_id": r.get("speaker_id", None),
            "sample_id": int(idx),
        }


def prepare_cv_subset(language: str, split: str, max_samples: int, seed: int):
    load_dataset, _, _ = _safe_loaders()
    ds = load_dataset("mozilla-foundation/common_voice_17_0", language, split=split)
    if max_samples > 0 and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    return ds


def collate_fn_builder(processor, sample_rate: int):
    def collate_fn(batch_rows: List[Dict]) -> Batch:
        speech_list = []
        text_list = []
        group_ids = []
        for row in batch_rows:
            audio = row["audio"]
            arr = torch.tensor(audio["array"], dtype=torch.float32)
            sr = int(audio["sampling_rate"])
            if sr != sample_rate:
                arr = torch.from_numpy(
                    __import__("torchaudio").functional.resample(arr.unsqueeze(0), sr, sample_rate).squeeze(0).numpy()
                )
            speech_list.append(arr.numpy())
            text_list.append(str(row.get("sentence", "")))
            group_ids.append(map_group(row.get("gender", "unknown"), row.get("age", "unknown")))

        inputs = processor(
            speech_list,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        labels = processor.tokenizer(text_list, return_tensors="pt", padding=True).input_ids
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is None:
            attention_mask = torch.ones_like(inputs.input_values, dtype=torch.long)

        labels[labels == processor.tokenizer.pad_token_id] = -100

        return Batch(
            input_values=inputs.input_values,
            attention_mask=attention_mask,
            labels=labels,
            group_ids=torch.tensor(group_ids, dtype=torch.long),
        )

    return collate_fn


def local_collate_fn_builder(processor, sample_rate: int):
    def collate_fn(batch_rows: List[Dict]) -> Batch:
        speech_list = []
        text_list = []
        group_ids = []

        for row in batch_rows:
            arr, sr = sf.read(row["wav_path"])
            if isinstance(arr, np.ndarray) and arr.ndim == 2:
                arr = arr.mean(axis=1)
            wav = torch.tensor(arr, dtype=torch.float32)
            if sr != sample_rate:
                wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, sample_rate).squeeze(0)

            speech_list.append(wav.numpy())
            text_list.append(str(row.get("sentence", "unknown")))

            gid = map_group(row.get("gender", "unknown"), row.get("age", "unknown"))
            if gid < 0:
                gid = map_group_fallback(row.get("speaker_id", None), int(row.get("sample_id", 0)))
            group_ids.append(gid)

        inputs = processor(
            speech_list,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        labels = processor.tokenizer(text_list, return_tensors="pt", padding=True).input_ids
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is None:
            attention_mask = torch.ones_like(inputs.input_values, dtype=torch.long)

        labels[labels == processor.tokenizer.pad_token_id] = -100

        return Batch(
            input_values=inputs.input_values,
            attention_mask=attention_mask,
            labels=labels,
            group_ids=torch.tensor(group_ids, dtype=torch.long),
        )

    return collate_fn


def train(args) -> Dict[str, float]:
    _, Wav2Vec2ForCTC, Wav2Vec2Processor = _safe_loaders()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    processor = Wav2Vec2Processor.from_pretrained(args.model_name)
    model = Wav2Vec2ForCTC.from_pretrained(args.model_name).to(device)

    local_csv = Path(args.local_csv)
    source = args.dataset_source
    if source == "auto":
        source = "local" if local_csv.exists() else "hf"

    if source == "local":
        if not local_csv.exists():
            raise ValueError(f"Local CSV not found: {local_csv}")
        ds = LocalAudioMetadataDataset(local_csv, args.max_samples, args.seed)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=local_collate_fn_builder(processor, args.sample_rate),
        )
    else:
        ds = prepare_cv_subset(args.language, args.split, args.max_samples, args.seed)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn_builder(processor, args.sample_rate),
        )

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    running_ctc = 0.0
    running_fair = 0.0
    step = 0

    for epoch in range(args.epochs):
        for batch in loader:
            step += 1
            input_values = batch.input_values.to(device)
            attention_mask = batch.attention_mask.to(device)
            labels = batch.labels.to(device)
            group_ids = batch.group_ids.to(device)

            outputs = model(input_values=input_values, attention_mask=attention_mask, labels=labels)
            ctc_loss = outputs.loss

            with torch.no_grad():
                logits_detached = outputs.logits.detach()

            # Per-example proxy losses from frame-level confidence spread.
            probs = F.softmax(logits_detached, dim=-1)
            frame_entropy = -(probs * torch.log(torch.clamp(probs, min=1e-8))).sum(dim=-1)
            sample_proxy_loss = frame_entropy.mean(dim=-1)
            fair_penalty = fairness_loss(sample_proxy_loss, group_ids)

            loss = ctc_loss + args.lambda_fair * fair_penalty

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            running_ctc += float(ctc_loss.item())
            running_fair += float(fair_penalty.item())

            if step % args.log_every == 0:
                print(
                    f"epoch={epoch+1} step={step} ctc={running_ctc/step:.4f} "
                    f"fair={running_fair/step:.4f} total={(running_ctc + args.lambda_fair * running_fair)/step:.4f}"
                )

            if args.max_steps > 0 and step >= args.max_steps:
                break

        if args.max_steps > 0 and step >= args.max_steps:
            break

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir / "fair_asr_model")
    processor.save_pretrained(out_dir / "fair_asr_model")

    metrics = {
        "avg_ctc_loss": running_ctc / max(step, 1),
        "avg_fairness_penalty": running_fair / max(step, 1),
        "steps": float(step),
        "lambda_fair": float(args.lambda_fair),
        "dataset_source": source,
    }
    (out_dir / "fair_train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train ASR with fairness loss on demographic groups.")
    parser.add_argument("--model_name", type=str, default="facebook/wav2vec2-base-960h")
    parser.add_argument("--dataset_source", type=str, default="auto", choices=["auto", "local", "hf"])
    parser.add_argument("--local_csv", type=str, default="data/common_voice_en_sample/metadata.csv")
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--max_samples", type=int, default=400)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lambda_fair", type=float, default=0.2)
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics = train(args)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
