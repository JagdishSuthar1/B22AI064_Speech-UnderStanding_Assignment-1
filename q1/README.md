# Q1: Multi-Stage Cepstral Feature Extraction & Phoneme Boundary Detection

## Overview

This repository implements a complete speech analysis pipeline for cepstral feature extraction and phoneme boundary detection. The project demonstrates manual implementation of signal processing techniques taught in the "Cepstrum" and "Windowing" lectures, including MFCC computation, spectral leakage analysis, voiced/unvoiced segmentation, and phonetic mapping using pre-trained Hugging Face models.

## Objective

The assignment focuses on implementing a multi-stage pipeline that:

1. **Manual MFCC/Cepstrum Engine**: Extract MFCC features without high-level libraries (manual implementation of pre-emphasis, windowing, FFT, Mel-filterbank, log-compression, and DCT)
2. **Spectral Leakage Analysis**: Measure spectral leakage and SNR across different windowing functions (Rectangular, Hamming, Hanning)
3. **Boundary Detection**: Detect voiced and unvoiced segments using quefrency regions of the cepstrum
4. **Phonetic Mapping**: Map detected segments to actual phonemes using Wav2Vec2 forced alignment and calculate RMSE

## Project Structure

```
.
├── README.md                          # This file
├── q1_report_final.md                 # Detailed technical report (4 pages max)
├── q1_report.pdf                      # PDF version of the report
├── q1_manifest.csv                    # Audio file manifest (paths and transcriptions)
├── requirements.lock.txt              # Python dependencies
│
├── Core Implementation Scripts:
├── mfcc_manual.py                     # Manual MFCC/Cepstrum extraction engine
├── leakage_snr.py                     # Spectral leakage and SNR analysis
├── voiced_unvoiced.py                 # Voiced/unvoiced boundary detection
├── phonetic_mapping.py                # Phonetic mapping with Hugging Face models
│
├── data/                              # Audio dataset
│   └── clips/
│       └── train_clean_360/           # LibriSpeech train-360 audio files
│
├── artifacts/q1/                      # Generated results and visualizations
│   ├── dataset/                       # Dataset metadata
│   ├── mfcc/                          # MFCC results and plots
│   │   └── mfcc_reference.png
│   ├── leakage_snr/                   # Spectral analysis results
│   │   ├── leakage_table.csv
│   │   └── snr_table.csv
│   ├── voiced_unvoiced/               # Boundary detection results
│   │   ├── boundaries.csv
│   │   └── boundary_*.png
│   └── phonetic_mapping/              # Forced alignment results
│       ├── rmse_table.csv
│       └── alignment_*.png
│
└── images/                            # Generated plots for report
    ├── mfcc_reference.png
    ├── leakage_comparison.png
    ├── snr_comparison.png
    ├── boundary_*.png
    └── alignment_*.png
```

## Installation

### Prerequisites

- Python 3.8+
- Virtual environment (venv or conda)
- Git

### Setup

1. **Clone or navigate to the repository:**
   ```bash
   cd assignment-1
   ```

2. **Create and activate virtual environment:**
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   
   # macOS/Linux
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.lock.txt
   ```

## Usage

### 1. Manual MFCC Extraction

```bash
python mfcc_manual.py
```

**Features:**
- Pre-emphasis filtering (α = 0.97)
- Hamming windowing (25 ms frames, 10 ms hop)
- 512-point FFT
- 26 Mel-filters
- 13 cepstral coefficients
- Real cepstrum computation

**Output:** MFCC features + visualization (PNG)

### 2. Spectral Leakage & SNR Analysis

```bash
python leakage_snr.py
```

**Analyzes:**
- Sidelobe-to-mainlobe power ratio (Rectangular, Hamming, Hann windows)
- SNR measurements at target levels (20 dB, 10 dB, 0 dB)
- Leakage comparison plots

**Output:** CSV tables + comparison plots

### 3. Voiced/Unvoiced Boundary Detection

```bash
python voiced_unvoiced.py
```

**Method:**
- Uses quefrency regions (low and high) from cepstrum
- Frame-by-frame voiced/unvoiced classification
- Smoothing + transition boundary extraction

**Output:** Boundary CSV + segmentation visualization

### 4. Phonetic Mapping with Forced Alignment

```bash
python phonetic_mapping.py
```

**Uses:**
- Facebook Wav2Vec2 CTC model (`facebook/wav2vec2-base-960h`)
- Forced alignment to detect phone boundaries
- RMSE calculation against manual boundaries

**Output:** RMSE table + alignment plots

## Results & Deliverables

### 1. **mfcc_manual.py**
   Manual MFCC/cepstrum extraction without high-level libraries
   - Hyperparameters: 25 ms frames, 10 ms hop, 512 FFT, 26 Mel-filters, 13 coefficients
   - Output: Feature matrices (1411×13, 1270×13 for reference clips)

### 2. **leakage_snr.py**
   Spectral analysis functions with comparison table
   - Leakage ratios: Rectangular (-17.2 dB), Hamming (-36.6 dB), Hann (-47.5 dB)
   - SNR validation: 20 dB, 10 dB, 0 dB (measured accurately)

### 3. **voiced_unvoiced.py**
   Boundary detection algorithm + visualization
   - Average 21.5 boundaries per clip (180-clip dataset)
   - Range: 0-52 boundaries depending on speech rate

### 4. **phonetic_mapping.py**
   Hugging Face forced alignment + RMSE computation
   - Model: facebook/wav2vec2-base-960h
   - Mean RMSE: 0.050 seconds

### 5. **q1_report.pdf**
   Technical report (max 4 pages) including:
   - Methods and hyperparameters
   - Representative plots and visualizations
   - RMSE comparison table
   - Experimental observations

## Key Results Summary

| Component | Metric | Value |
|-----------|--------|-------|
| **MFCC** | Frame length | 25 ms |
| | FFT size | 512 |
| | Mel filters | 26 |
| | Coefficients | 13 |
| **Leakage** | Hann window | -47.48 dB |
| | Hamming window | -36.62 dB |
| | Rectangular window | -17.20 dB |
| **V/UV** | Avg boundaries/clip | 21.5 |
| **RMSE** | Mean error | 0.050 sec |

## Dataset

- **Source:** LibriSpeech (train-360 split)
- **Total Clips:** 180 audio files
- **Sample Rate:** 16 kHz
- **Format:** FLAC
