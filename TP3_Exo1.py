# %% [markdown]
# # Exercise 1 – BloodMNIST Dataset Loading & Exploration
# 8-class blood cell microscopy classification (224×224 images)

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import medmnist
from medmnist import BloodMNIST
import numpy as np
import matplotlib.pyplot as plt
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from torchvision.transforms import RandomHorizontalFlip, RandomRotation, ColorJitter

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# %%
# Class names for BloodMNIST
CLASS_NAMES = [
    'Basophil', 'Eosinophil', 'Erythroblast', 'Immature Granulocyte',
    'Lymphocyte', 'Monocyte', 'Neutrophil', 'Platelet'
]

# %%
# Data transforms
# Training: with augmentation
train_transform = Compose([
    Resize((224, 224)),  # VGG16 expects 224x224
    RandomHorizontalFlip(p=0.5),
    RandomRotation(degrees=15),
    ColorJitter(brightness=0.1, contrast=0.1),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet stats
])

# Validation/Test: no augmentation
eval_transform = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# %%
# Download and load datasets
train_dataset = BloodMNIST(split='train', transform=train_transform, download=True)
val_dataset   = BloodMNIST(split='val',   transform=eval_transform, download=True)
test_dataset  = BloodMNIST(split='test',  transform=eval_transform, download=True)

print(f"Train samples:      {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples:       {len(test_dataset)}")

# %%
# Create DataLoaders
batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2)

# Check batch
images, labels = next(iter(train_loader))
print(f"Batch image shape: {images.shape}")   # [16, 3, 224, 224]
print(f"Batch label shape: {labels.shape}")   # [16, 1]
print(f"Unique labels in batch: {torch.unique(labels)}")

# %%
# Visualize samples from each class
def show_class_samples(dataset, class_names, num_per_class=2):
    fig, axes = plt.subplots(len(class_names), num_per_class, figsize=(8, 20))
    
    for class_idx in range(len(class_names)):
        # Find indices for this class
        indices = []
        for i in range(len(dataset)):
            if dataset[i][1].item() == class_idx:
                indices.append(i)
            if len(indices) >= num_per_class:
                break
        
        for j in range(num_per_class):
            img, _ = dataset[indices[j]]
            # Denormalize for display
            img_display = img.numpy().transpose(1, 2, 0)
            img_display = img_display * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img_display = np.clip(img_display, 0, 1)
            
            axes[class_idx, j].imshow(img_display)
            axes[class_idx, j].axis('off')
            if j == 0:
                axes[class_idx, j].set_ylabel(class_names[class_idx], fontsize=10)
    
    plt.suptitle("BloodMNIST - 8 Classes of Blood Cells", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()

show_class_samples(train_dataset, CLASS_NAMES)

# %%
# Check class distribution
train_labels = [train_dataset[i][1].item() for i in range(len(train_dataset))]
unique, counts = np.unique(train_labels, return_counts=True)
print("\nTraining set class distribution:")
for cls, count in zip(unique, counts):
    print(f"  {CLASS_NAMES[int(cls)]:<25}: {count:>5} images ({count/len(train_labels)*100:5.1f}%)")

# %%
# Test with different batch sizes
for bs in [8, 16, 32]:
    loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=2)
    images, labels = next(iter(loader))
    print(f"Batch size {bs}: image shape = {images.shape}")

print("\nDataset loading complete!")