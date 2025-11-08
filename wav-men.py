#!/usr/bin/env python3
import os
import torch
import torchaudio
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from pathlib import Path

# ─────────────────────────────────────────────
# Speechster: WAV → Mel Spectrogram PNG Exporter
# Matches ai_stream.py preprocessing perfectly
# ─────────────────────────────────────────────

DATA_DIR = Path("./train")           # Input: original .wav folders (e.g., train/yes/, train/no/, etc.)
OUT_DIR = Path("./dataset_mel")      # Output: spectrogram PNGs for CNN training

OUT_DIR.mkdir(parents=True, exist_ok=True)

# MelSpectrogram params identical to ai_stream.py
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_fft=1024,
    hop_length=512,
    n_mels=128
)

amp_to_db = torchaudio.transforms.AmplitudeToDB()

def convert_to_mel_png(wav_path, out_path):
    waveform, sr = torchaudio.load(wav_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    mel = mel_transform(waveform)
    mel_db = amp_to_db(mel)

    # Normalize to [0, 1] for consistent contrast
    mel_db = mel_db.numpy()[0]
    mel_db -= mel_db.min()
    mel_db /= mel_db.max() + 1e-9

    # Save as PNG (colormap = magma)
    plt.imsave(out_path, mel_db, cmap="magma")

# ─────────────────────────────────────────────
# Gather all WAV files recursively
# ─────────────────────────────────────────────
wav_files = list(DATA_DIR.rglob("*.wav"))
print(f"\n🎧 Found {len(wav_files)} WAV files in {DATA_DIR.resolve()}")
print(f"🖼️  Saving mel-spectrograms to: {OUT_DIR.resolve()}\n")

# ─────────────────────────────────────────────
# Convert all files with progress bar
# ─────────────────────────────────────────────
for wav_path in tqdm(wav_files, desc="Converting", unit="file"):
    try:
        rel_path = wav_path.relative_to(DATA_DIR)
        out_path = OUT_DIR / rel_path.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        convert_to_mel_png(wav_path, out_path)
    except Exception as e:
        print(f"⚠️  Failed to process {wav_path}: {e}")

print("\n✅ Conversion complete! PNG spectrograms are ready in dataset_mel/")

