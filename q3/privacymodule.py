from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


@dataclass
class TargetProfile:
    gender: str  # e.g. male/female
    age: str  # e.g. young/old


def profile_to_vector(profile: TargetProfile, device: torch.device) -> torch.Tensor:
    gender_id = 0 if profile.gender.lower().startswith("m") else 1
    age_id = 0 if profile.age.lower().startswith("y") else 1
    return torch.tensor([gender_id, age_id], dtype=torch.float32, device=device)


class PrivacyPreservingVoiceMapper(nn.Module):
    """A compact conditional spectrogram mapper.

    Input: log-mel [B, M, T]
    Output: transformed log-mel [B, M, T]
    """

    def __init__(self, n_mels: int = 80, cond_dim: int = 2, hidden: int = 192):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.cond = nn.Linear(cond_dim, hidden)
        self.decoder = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden, n_mels, kernel_size=5, padding=2),
        )

    def forward(self, log_mel: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.encoder(log_mel)
        c = self.cond(cond).unsqueeze(-1)
        h = h + c
        return self.decoder(h)


class BiometricClassifier(nn.Module):
    """Predicts demographic traits from transformed features (adversarial head target)."""

    def __init__(self, n_mels: int = 80, hidden: int = 128, out_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ASRContentLoss(nn.Module):
    """A lightweight linguistic-preservation loss using CTC-ready logits.

    This expects frozen ASR logits for original and transformed audio and penalizes divergence.
    """

    def __init__(self):
        super().__init__()

    def forward(self, logits_orig: torch.Tensor, logits_priv: torch.Tensor) -> torch.Tensor:
        p = F.log_softmax(logits_orig, dim=-1)
        q = F.log_softmax(logits_priv, dim=-1)
        p_prob = p.exp().detach()
        return F.kl_div(q, p_prob, reduction="batchmean")


def make_mel_transforms(sample_rate: int = 16000, n_mels: int = 80):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=400,
        hop_length=160,
        n_mels=n_mels,
    )
    inv = torchaudio.transforms.InverseMelScale(
        n_stft=201,
        n_mels=n_mels,
        sample_rate=sample_rate,
    )
    griffin = torchaudio.transforms.GriffinLim(n_fft=400, hop_length=160)
    return mel, inv, griffin


def waveform_to_logmel(wav: torch.Tensor, mel_transform) -> torch.Tensor:
    mel = mel_transform(wav)
    return torch.log(torch.clamp(mel, min=1e-5))


def logmel_to_waveform(log_mel: torch.Tensor, inv_mel_transform, griffin_lim) -> torch.Tensor:
    mel = torch.exp(log_mel)
    spec = inv_mel_transform(mel)
    wav = griffin_lim(spec)
    return wav


def heuristic_voice_obfuscation(
    wav: torch.Tensor,
    sample_rate: int,
    target_profile: TargetProfile,
) -> torch.Tensor:
    """Deterministic trait obfuscation fallback.

    This does not require model training and is useful for demos.
    """

    if wav.dim() == 1:
        wav = wav.unsqueeze(0)

    rate = sample_rate
    is_female_target = target_profile.gender.lower().startswith("f")
    is_young_target = target_profile.age.lower().startswith("y")

    pitch_factor = 1.10 if is_female_target else 0.93
    speed_factor = 1.06 if is_young_target else 0.95

    new_rate = int(rate * pitch_factor)
    wav_pitch = torchaudio.functional.resample(wav, rate, new_rate)
    wav_pitch = torchaudio.functional.resample(wav_pitch, new_rate, rate)

    speed_rate = int(rate * speed_factor)
    wav_speed = torchaudio.functional.resample(wav_pitch, rate, speed_rate)
    wav_speed = torchaudio.functional.resample(wav_speed, speed_rate, rate)

    if is_female_target:
        b0, b1, b2, a0, a1, a2 = 1.0, -1.8, 0.81, 1.0, -1.6, 0.64
    else:
        b0, b1, b2, a0, a1, a2 = 1.0, -1.2, 0.36, 1.0, -1.0, 0.30

    filtered = torchaudio.functional.lfilter(wav_speed, a_coeffs=torch.tensor([a0, a1, a2]), b_coeffs=torch.tensor([b0, b1, b2]))
    peak = torch.clamp(filtered.abs().max(), min=1e-6)
    return (0.95 * filtered / peak).squeeze(0)


def privacy_objective(
    content_loss: torch.Tensor,
    biometric_logits: torch.Tensor,
    target_trait_labels: torch.Tensor,
    lambda_privacy: float = 0.5,
) -> torch.Tensor:
    privacy_ce = F.cross_entropy(biometric_logits, target_trait_labels)
    return content_loss + lambda_privacy * privacy_ce


def encode_trait_label(gender: str, age: str) -> int:
    g = 0 if gender.lower().startswith("m") else 1
    a = 0 if age.lower().startswith("y") else 1
    return g * 2 + a
