# %% [markdown]
# # Exercise 2 – Transfer Learning: Feature Extraction with VGG16
# Freeze all convolutional layers, replace classifier head for 8 classes

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import vgg16, VGG16_Weights
import medmnist
from medmnist import BloodMNIST
import numpy as np
import matplotlib.pyplot as plt
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from torchvision.transforms import RandomHorizontalFlip, RandomRotation, ColorJitter
from tqdm import tqdm
from time import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import os

# %%
# ---- Configuration ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

CLASS_NAMES = [
    'Basophil', 'Eosinophil', 'Erythroblast', 'Immature Granulocyte',
    'Lymphocyte', 'Monocyte', 'Neutrophil', 'Platelet'
]
NUM_CLASSES = len(CLASS_NAMES)

# %%
# ---- Data Loading ----
train_transform = Compose([
    Resize((224, 224)),
    RandomHorizontalFlip(p=0.5),
    RandomRotation(degrees=15),
    ColorJitter(brightness=0.1, contrast=0.1),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

batch_size = 16
train_dataset = BloodMNIST(split='train', transform=train_transform, download=True)
val_dataset   = BloodMNIST(split='val',   transform=eval_transform, download=True)
test_dataset  = BloodMNIST(split='test',  transform=eval_transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

# %%
# ---- Build Feature Extractor Model ----
def build_vgg16_feature_extractor(num_classes=8, freeze_backbone=True):
    """
    Load VGG16 pre-trained on ImageNet, freeze conv layers,
    replace classifier head for num_classes.
    
    Args:
        num_classes: Number of output classes
        freeze_backbone: If True, freeze all conv layers (Feature Extraction mode)
    
    Returns:
        model: Modified VGG16
    """
    # Load pre-trained VGG16 with best available weights
    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    
    # Freeze convolutional layers
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    
    # Replace classifier head
    # Original VGG16 classifier: Linear(25088→4096) → ReLU → Dropout → Linear(4096→4096) → ReLU → Dropout → Linear(4096→1000)
    model.classifier = nn.Sequential(
        nn.Linear(25088, 4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(4096, num_classes)
    )
    
    return model

# %%
# Instantiate model
model_fe = build_vgg16_feature_extractor(num_classes=NUM_CLASSES, freeze_backbone=True)
model_fe = model_fe.to(device)

# Count trainable parameters
total_params = sum(p.numel() for p in model_fe.parameters())
trainable_params = sum(p.numel() for p in model_fe.parameters() if p.requires_grad)
frozen_params = total_params - trainable_params

print(f"\n--- VGG16 Feature Extractor ---")
print(f"Total parameters:      {total_params:,}")
print(f"Trainable parameters:  {trainable_params:,}")
print(f"Frozen parameters:     {frozen_params:,}")
print(f"Trainable layers:      {[name for name, p in model_fe.named_parameters() if p.requires_grad]}")

# %%
# Quick test
dummy_input = torch.randn(2, 3, 224, 224).to(device)
output = model_fe(dummy_input)
print(f"\nDummy output shape: {output.shape}")  # [2, 8]

print("\nVGG16 Feature Extractor model ready!")