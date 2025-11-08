import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# You can tweak batch_size depending on your GPU/CPU
BATCH_SIZE = 32

# Path to your split dataset folder
DATASET_PATH = "dataset_mel_split"

# The Speechster dataset likely uses log-mel images
# Adjust this if yours are raw audio tensors instead
transform = transforms.Compose([
    transforms.Grayscale(),          # just in case it's RGB
    transforms.Resize((64, 64)),     # consistent input shape
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load datasets (only test needed for confusion matrix)
test_dataset = datasets.ImageFolder(root=f"{DATASET_PATH}/test", transform=transform)

# DataLoader
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Extract class names from dataset
class_names = test_dataset.classes

