#!/usr/bin/env python3
"""
confusion_matrix.py — Generate confusion matrix and heatmap for trained Speechster CNN
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torchvision import datasets, transforms, models
import os

# ─────────────────────────────────────────────
# ⚙️ Config
# ─────────────────────────────────────────────
DATASET_ROOT = "dataset_mel_split"
MODEL_PATH = "cnn_model.pth"
IMG_SIZE = 128
BATCH_SIZE = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
# 🧩 Data
# ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(os.path.join(DATASET_ROOT, "test"), transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
class_names = test_dataset.classes
num_classes = len(class_names)

# ─────────────────────────────────────────────
# 🧱 Model (same as training)
# ─────────────────────────────────────────────
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# ─────────────────────────────────────────────
# 🧪 Evaluate & build confusion matrix
# ─────────────────────────────────────────────
print("🔍 Generating confusion matrix...")
all_labels, all_preds = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

cm = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

# ─────────────────────────────────────────────
# 🎨 Plot heatmap
# ─────────────────────────────────────────────
plt.figure(figsize=(14, 10))
sns.heatmap(
    cm_norm,
    xticklabels=class_names,
    yticklabels=class_names,
    cmap="inferno",
    square=True,
    cbar_kws={"label": "Misclassification Rate"}
)

plt.title("🧠 Speechster Phonetic Confusion Heatmap", fontsize=16)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

