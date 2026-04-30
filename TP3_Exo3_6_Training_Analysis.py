# %% [markdown]
# # Exercises 3-6 – Training, Fine-Tuning Levels 1 & 2, Analysis & Visualization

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
import copy

# %%
# ---- Configuration ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

CLASS_NAMES = [
    'Basophil', 'Eosinophil', 'Erythroblast', 'Immature Granulocyte',
    'Lymphocyte', 'Monocyte', 'Neutrophil', 'Platelet'
]
NUM_CLASSES = len(CLASS_NAMES)

# %%
# ---- Data ----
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

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# %%
# ---- Model Builders ----
def build_vgg16_feature_extractor(num_classes=8):
    """Feature Extraction: all conv layers frozen."""
    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    for param in model.features.parameters():
        param.requires_grad = False
    model.classifier = nn.Sequential(
        nn.Linear(25088, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096, num_classes)
    )
    return model

def build_vgg16_finetune_l1(num_classes=8):
    """
    Fine-Tuning Level 1: Unfreeze last conv block (layers 24-30).
    VGG16 features has 5 blocks. Last block = layers 24-30.
    """
    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    
    # First freeze all conv layers
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Unfreeze last conv block (indices 24 to 30)
    for i in range(24, len(model.features)):
        for param in model.features[i].parameters():
            param.requires_grad = True
    
    model.classifier = nn.Sequential(
        nn.Linear(25088, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096, num_classes)
    )
    return model

def build_vgg16_finetune_l2(num_classes=8):
    """
    Fine-Tuning Level 2: Unfreeze last 2 conv blocks (layers 17-30).
    VGG16 features: Block 4 = layers 17-23, Block 5 = layers 24-30.
    """
    model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    
    # First freeze all conv layers
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Unfreeze last 2 conv blocks (indices 17 to 30)
    for i in range(17, len(model.features)):
        for param in model.features[i].parameters():
            param.requires_grad = True
    
    model.classifier = nn.Sequential(
        nn.Linear(25088, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096, num_classes)
    )
    return model

# %%
# ---- Training & Evaluation Functions ----
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.squeeze().long().to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    
    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        images, labels = images.to(device), labels.squeeze().long().to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct / total
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    return running_loss / total, accuracy, precision, recall, f1, cm

def train_full(model, train_loader, val_loader, optimizer, criterion, epochs, device, 
               strategy_name="Model", scheduler=None):
    """Full training loop with history tracking."""
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_precision': [], 'val_recall': [], 'val_f1': []
    }
    best_val_acc = 0.0
    best_model = None
    
    for epoch in range(epochs):
        t0 = time()
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, val_prec, val_rec, val_f1, _ = evaluate(
            model, val_loader, criterion, device
        )
        
        if scheduler:
            scheduler.step()
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_precision'].append(val_prec)
        history['val_recall'].append(val_rec)
        history['val_f1'].append(val_f1)
        
        epoch_time = time() - t0
        print(f"Epoch {epoch+1:2d}/{epochs} ({epoch_time:.0f}s) | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = copy.deepcopy(model.state_dict())
    
    return history, best_model

# %%
# ---- Common Training Parameters ----
criterion = nn.CrossEntropyLoss()
EPOCHS = 10

# %%
# ============================================================
# STRATEGY 1: FEATURE EXTRACTION (Exo 3)
# ============================================================
print("\n" + "="*60)
print("STRATEGY 1: FEATURE EXTRACTION")
print("="*60)

model_fe = build_vgg16_feature_extractor(NUM_CLASSES).to(device)
optimizer_fe = optim.Adam(model_fe.classifier.parameters(), lr=0.001)

print("Trainable parameters:")
for name, p in model_fe.named_parameters():
    if p.requires_grad:
        print(f"  {name}: {p.numel():,}")

history_fe, best_model_fe = train_full(
    model_fe, train_loader, val_loader, optimizer_fe, criterion, 
    epochs=EPOCHS, device=device, strategy_name="Feature Extraction"
)

# Load best model and test
model_fe.load_state_dict(best_model_fe)
test_loss_fe, test_acc_fe, test_prec_fe, test_rec_fe, test_f1_fe, test_cm_fe = evaluate(
    model_fe, test_loader, criterion, device
)
print(f"\n--- Feature Extraction Test Results ---")
print(f"Accuracy:  {test_acc_fe:.4f}")
print(f"Precision: {test_prec_fe:.4f}")
print(f"Recall:    {test_rec_fe:.4f}")
print(f"F1-Score:  {test_f1_fe:.4f}")

# %%
# ============================================================
# STRATEGY 2: FINE-TUNING LEVEL 1 (Exo 4)
# ============================================================
print("\n" + "="*60)
print("STRATEGY 2: FINE-TUNING LEVEL 1 (Last Conv Block)")
print("="*60)

model_ft1 = build_vgg16_finetune_l1(NUM_CLASSES).to(device)
# Lower learning rate for fine-tuning
optimizer_ft1 = optim.Adam([
    {'params': model_ft1.features.parameters(), 'lr': 0.0001},  # fine-tuned layers
    {'params': model_ft1.classifier.parameters(), 'lr': 0.001}   # new classifier
])

print("Trainable parameters:")
for name, p in model_ft1.named_parameters():
    if p.requires_grad:
        print(f"  {name}: {p.numel():,}")

scheduler_ft1 = optim.lr_scheduler.StepLR(optimizer_ft1, step_size=5, gamma=0.5)

history_ft1, best_model_ft1 = train_full(
    model_ft1, train_loader, val_loader, optimizer_ft1, criterion,
    epochs=EPOCHS, device=device, strategy_name="Fine-Tuning L1", scheduler=scheduler_ft1
)

# Test
model_ft1.load_state_dict(best_model_ft1)
test_loss_ft1, test_acc_ft1, test_prec_ft1, test_rec_ft1, test_f1_ft1, test_cm_ft1 = evaluate(
    model_ft1, test_loader, criterion, device
)
print(f"\n--- Fine-Tuning L1 Test Results ---")
print(f"Accuracy:  {test_acc_ft1:.4f}")
print(f"Precision: {test_prec_ft1:.4f}")
print(f"Recall:    {test_rec_ft1:.4f}")
print(f"F1-Score:  {test_f1_ft1:.4f}")

# %%
# ============================================================
# STRATEGY 3: FINE-TUNING LEVEL 2 (Exo 5)
# ============================================================
print("\n" + "="*60)
print("STRATEGY 3: FINE-TUNING LEVEL 2 (Last 2 Conv Blocks)")
print("="*60)

model_ft2 = build_vgg16_finetune_l2(NUM_CLASSES).to(device)
# Even lower learning rate when unfreezing more layers
optimizer_ft2 = optim.Adam([
    {'params': model_ft2.features.parameters(), 'lr': 0.00001},
    {'params': model_ft2.classifier.parameters(), 'lr': 0.0001}
])

print("Trainable parameters:")
for name, p in model_ft2.named_parameters():
    if p.requires_grad:
        print(f"  {name}: {p.numel():,}")

scheduler_ft2 = optim.lr_scheduler.StepLR(optimizer_ft2, step_size=5, gamma=0.5)

history_ft2, best_model_ft2 = train_full(
    model_ft2, train_loader, val_loader, optimizer_ft2, criterion,
    epochs=EPOCHS, device=device, strategy_name="Fine-Tuning L2", scheduler=scheduler_ft2
)

# Test
model_ft2.load_state_dict(best_model_ft2)
test_loss_ft2, test_acc_ft2, test_prec_ft2, test_rec_ft2, test_f1_ft2, test_cm_ft2 = evaluate(
    model_ft2, test_loader, criterion, device
)
print(f"\n--- Fine-Tuning L2 Test Results ---")
print(f"Accuracy:  {test_acc_ft2:.4f}")
print(f"Precision: {test_prec_ft2:.4f}")
print(f"Recall:    {test_rec_ft2:.4f}")
print(f"F1-Score:  {test_f1_ft2:.4f}")

# %%
# ============================================================
# COMPARISON & VISUALIZATION (Exo 6)
# ============================================================
print("\n" + "="*60)
print("COMPARISON OF ALL STRATEGIES")
print("="*60)

# Summary table
print(f"\n{'Strategy':<30} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
print("-" * 70)
for name, acc, prec, rec, f1 in [
    ("Feature Extraction", test_acc_fe, test_prec_fe, test_rec_fe, test_f1_fe),
    ("Fine-Tuning L1", test_acc_ft1, test_prec_ft1, test_rec_ft1, test_f1_ft1),
    ("Fine-Tuning L2", test_acc_ft2, test_prec_ft2, test_rec_ft2, test_f1_ft2)
]:
    print(f"{name:<30} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}")

# %%
# ---- Plot Training Curves ----
def plot_comparison_curves(histories, labels, colors, figsize=(16, 10)):
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    metrics = [
        ('train_loss', 'val_loss', 'Loss'),
        ('train_acc', 'val_acc', 'Accuracy'),
        ('val_f1', None, 'Validation F1-Score')
    ]
    
    for idx, (train_key, val_key, title) in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        
        for hist, label, color in zip(histories, labels, colors):
            if train_key in hist:
                ax.plot(hist[train_key], marker='o', color=color, linestyle='-',
                       label=f'{label} Train')
            if val_key and val_key in hist:
                ax.plot(hist[val_key], marker='s', color=color, linestyle='--',
                       label=f'{label} Val')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Confusion matrices row
    cms = [test_cm_fe, test_cm_ft1, test_cm_ft2]
    cm_labels = labels
    for idx, (cm, label) in enumerate(zip(cms, cm_labels)):
        ax = axes[1, idx]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                   cbar=False, annot_kws={'size': 7})
        ax.set_title(f'Confusion Matrix - {label}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=6)
        ax.set_yticklabels(CLASS_NAMES, rotation=0, fontsize=6)
    
    plt.tight_layout()
    plt.show()

histories = [history_fe, history_ft1, history_ft2]
labels = ['Feature Extraction', 'Fine-Tuning L1', 'Fine-Tuning L2']
colors = ['#2196F3', '#FF9800', '#4CAF50']

plot_comparison_curves(histories, labels, colors)

# %%
# ---- Overfitting Analysis ----
def analyze_overfitting(history, label):
    """Analyze gap between train and validation accuracy."""
    final_train_acc = history['train_acc'][-1]
    final_val_acc = history['val_acc'][-1]
    gap = final_train_acc - final_val_acc
    print(f"\n{label}:")
    print(f"  Final Train Acc: {final_train_acc:.4f}")
    print(f"  Final Val Acc:   {final_val_acc:.4f}")
    print(f"  Gap (Overfitting indicator): {gap:.4f}")
    
    if gap > 0.05:
        print(f"  ⚠️ Overfitting detected (gap > 5%)")
    elif gap > 0.02:
        print(f"  ⚡ Slight overfitting detected (2-5%)")
    else:
        print(f"  ✅ Good generalization (gap < 2%)")

for hist, label in zip(histories, labels):
    analyze_overfitting(hist, label)

# %%
# ---- Discussion ----
print("\n" + "="*60)
print("ANALYSIS & DISCUSSION")
print("="*60)
print("""
1. FEATURE EXTRACTION vs FINE-TUNING:
   Feature Extraction uses pre-trained VGG16 as a fixed feature extractor.
   It trains quickly but may not adapt well to medical imaging specifics.
   Fine-Tuning adapts the pre-trained features to our specific domain,
   typically achieving better accuracy at the risk of overfitting.

2. FINE-TUNING LEVEL 1 vs LEVEL 2:
   - L1 (last block): Moderate adaptation, lower overfitting risk.
     Suitable when the new dataset is somewhat similar to ImageNet.
   - L2 (last 2 blocks): Greater adaptation, higher overfitting risk.
     Better when the domain gap is larger, but requires careful
     regularization and lower learning rates.

3. OVERFITTING PREVENTION STRATEGIES:
   - Use progressive unfreezing (start with L1, then L2)
   - Lower learning rates for fine-tuned layers
   - Add dropout layers
   - Use data augmentation (we already do)
   - Early stopping based on validation performance
   - Weight decay (L2 regularization)

4. BLOODMNIST vs IMAGENET DOMAIN GAP:
   Blood cell microscopy images differ significantly from natural
   images in ImageNet. This justifies fine-tuning, especially
   deeper layers that capture more domain-specific features.
""")