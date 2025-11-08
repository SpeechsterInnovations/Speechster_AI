#!/usr/bin/env python3
"""
train-test-val.py — Trains and evaluates a CNN on mel-spectrogram PNGs.
Compatible with dataset_mel_split/ (train/val/test folders).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import numpy as np
import os
from tqdm import tqdm

# ─────────────────────────────────────────────
# 🧩 Config
# ─────────────────────────────────────────────
DATASET_ROOT = "dataset_mel_split"
BATCH_SIZE = 20
IMG_SIZE = 128
EPOCHS = 10
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
# 🎨 Data transforms
# ─────────────────────────────────────────────
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ]),
    "val": transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ]),
    "test": transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ]),
}

# ─────────────────────────────────────────────
# 📦 Load datasets
# ─────────────────────────────────────────────
print("\n📁 Loading dataset_mel_split...")
train_data = datasets.ImageFolder(os.path.join(DATASET_ROOT, "train"), transform=data_transforms["train"])
val_data   = datasets.ImageFolder(os.path.join(DATASET_ROOT, "val"), transform=data_transforms["val"])
test_data  = datasets.ImageFolder(os.path.join(DATASET_ROOT, "test"), transform=data_transforms["test"])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

class_names = train_data.classes
num_classes = len(class_names)

print(f"🧠 Classes ({num_classes}): {class_names}")

# ─────────────────────────────────────────────
# 🧱 Model setup
# ─────────────────────────────────────────────
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ─────────────────────────────────────────────
# 🚀 Training loop with progress bar
# ─────────────────────────────────────────────
for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    # tqdm progress bar
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", unit="batch")

    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

        batch_acc = 100 * correct / total
        avg_loss = running_loss / (len(progress_bar) or 1)

        # Update progress bar info
        progress_bar.set_postfix({
            "Loss": f"{avg_loss:.4f}",
            "Acc": f"{batch_acc:.2f}%"
        })

    train_acc = 100 * correct / total

    # ─────────────────────────────────────────────
    # 💡 Validation phase
    # ─────────────────────────────────────────────
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (preds == labels).sum().item()

    val_acc = 100 * val_correct / val_total

    print(f"\n✅ Epoch {epoch+1}/{EPOCHS} complete | "
          f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | "
          f"Avg Loss: {avg_loss:.4f}\n")

    # ✅ Save checkpoint after each epoch
    torch.save(model.state_dict(), f"checkpoint_epoch{epoch+1}.pth")
    print(f"💾 Saved checkpoint for epoch {epoch+1}")



# ─────────────────────────────────────────────
# 🧾 Final evaluation on test set
# ─────────────────────────────────────────────
print("\n🧪 Evaluating on test set...")
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("\n📊 Classification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=3))

# ─────────────────────────────────────────────
# 💾 Save model
# ─────────────────────────────────────────────
torch.save(model.state_dict(), "cnn_model.pth")
print("\n✅ Saved trained model as cnn_model.pth\n")

