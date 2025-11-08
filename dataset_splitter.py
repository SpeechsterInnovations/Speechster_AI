#!/usr/bin/env python3
"""
split_dataset.py — Randomly splits dataset_mel/ into train/val/test subsets (80/10/10).
"""

import os
import shutil
import random
from pathlib import Path

# Input + Output directories
SOURCE_DIR = Path("dataset_mel")
OUTPUT_DIR = Path("dataset_mel_split")

# Split ratios: (train, val, test)
SPLIT_RATIOS = (0.8, 0.1, 0.1)

# Ensure reproducibility
random.seed(42)

def split_class_folder(class_dir):
    images = list(class_dir.glob("*.png"))
    if not images:
        print(f"⚠️  Skipping empty folder: {class_dir}")
        return

    random.shuffle(images)
    n = len(images)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val = int(n * SPLIT_RATIOS[1])
    n_test = n - n_train - n_val

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split_name, files in splits.items():
        out_dir = OUTPUT_DIR / split_name / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, out_dir / f.name)

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    classes = [d for d in SOURCE_DIR.iterdir() if d.is_dir()]
    print(f"\n📦 Found {len(classes)} classes in {SOURCE_DIR}")
    for class_dir in classes:
        split_class_folder(class_dir)
    print(f"\n✅ Done! Split dataset created at: {OUTPUT_DIR.resolve()}")
    print("├── train/")
    print("├── val/")
    print("└── test/")

if __name__ == "__main__":
    main()

