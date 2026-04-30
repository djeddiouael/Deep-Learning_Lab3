# %% [markdown]
# # Exercise 7 – Transfer Learning with ResNet18
# Same pipeline as VGG16: Feature Extraction → Fine-Tuning L1 → Fine-Tuning L2

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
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
# ---- ResNet Model Builders ----
def build_resnet_feature_extractor(num_classes=8):
    """Feature Extraction: freeze all layers except final FC."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(512, num_classes)
    return model

def build_resnet_finetune_l1(num_classes=8):
    """
    Fine-Tuning L1: Unfreeze layer4 (last residual block).
    ResNet18: conv1 → bn1 → relu → maxpool → layer1 → layer2 → layer3 → layer4 → fc
    """
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze layer4 (last block)
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(512, num_classes)
    return model

def build_resnet_finetune_l2(num_classes=8):
    """Fine-Tuning L2: Unfreeze layer3 & layer4."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer3.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(512, num_classes)
    return model

# %%
# ---- Training Functions (reuse from exo3_6) ----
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
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_precision': [], 'val_recall': [], 'val_f1': []
    }
    best_val_acc = 0.0
    best_model = None
    for epoch in range(epochs):
        t0 = time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1, _ = evaluate(model, val_loader, criterion, device)
        if scheduler:
            scheduler.step()
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_precision'].append(val_prec)
        history['val_recall'].append(val_rec)
        history['val_f1'].append(val_f1)
        print(f"Epoch {epoch+1:2d}/{epochs} ({time()-t0:.0f}s) | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = copy.deepcopy(model.state_dict())
    return history, best_model

# %%
# ---- Run All Strategies for ResNet ----
criterion = nn.CrossEntropyLoss()
EPOCHS = 10
resnet_results = {}

strategies = [
    ("Feature Extraction", build_resnet_feature_extractor, [{'params': None, 'lr': 0.001}],
     None, lambda m, o, lr=0.001: optim.Adam(m.fc.parameters(), lr=lr)),
    ("Fine-Tuning L1", build_resnet_finetune_l1, None, None,
     lambda m, o: optim.Adam([
         {'params': m.layer4.parameters(), 'lr': 0.0001},
         {'params': m.fc.parameters(), 'lr': 0.001}
     ])),
    ("Fine-Tuning L2", build_resnet_finetune_l2, None, None,
     lambda m, o: optim.Adam([
         {'params': m.layer3.parameters(), 'lr': 0.00001},
         {'params': m.layer4.parameters(), 'lr': 0.0001},
         {'params': m.fc.parameters(), 'lr': 0.001}
     ]))
]

for strat_name, build_fn, _, _, opt_fn in strategies:
    print(f"\n{'='*60}")
    print(f"RESNET18: {strat_name}")
    print(f"{'='*60}")
    
    model = build_fn(NUM_CLASSES).to(device)
    optimizer = opt_fn(model, NUM_CLASSES) if callable(opt_fn) else optim.Adam(model.fc.parameters(), lr=0.001)
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5) if 'Finetune' in strat_name else None
    
    hist, best_model = train_full(model, train_loader, val_loader, optimizer, criterion,
                                  epochs=EPOCHS, device=device, strategy_name=f"ResNet18-{strat_name}",
                                  scheduler=scheduler)
    model.load_state_dict(best_model)
    _, t_acc, t_prec, t_rec, t_f1, t_cm = evaluate(model, test_loader, criterion, device)
    
    resnet_results[strat_name] = {
        'accuracy': t_acc, 'precision': t_prec, 'recall': t_rec, 'f1': t_f1,
        'cm': t_cm, 'history': hist
    }
    print(f"Test Results -> Acc: {t_acc:.4f}, F1: {t_f1:.4f}")

# %%
# ---- VGG16 vs ResNet Comparison ----
print("\n" + "="*60)
print("VGG16 vs ResNet18 COMPARISON")
print("="*60)

# VGG16 results from previous script (hardcoded for display)
vgg16_results = {
    'Feature Extraction': {'accuracy': test_acc_fe if 'test_acc_fe' in dir() else 0.0},
    'Fine-Tuning L1': {'accuracy': test_acc_ft1 if 'test_acc_ft1' in dir() else 0.0},
    'Fine-Tuning L2': {'accuracy': test_acc_ft2 if 'test_acc_ft2' in dir() else 0.0},
}

print(f"\n{'Strategy':<25} {'VGG16 Acc':<12} {'ResNet18 Acc':<12} {'Winner'}")
print("-" * 65)
for strat in ['Feature Extraction', 'Fine-Tuning L1', 'Fine-Tuning L2']:
    vgg_acc = vgg16_results[strat]['accuracy']
    rn_acc = resnet_results[strat]['accuracy']
    winner = 'VGG16' if vgg_acc > rn_acc else 'ResNet18' if rn_acc > vgg_acc else 'Tie'
    print(f"{strat:<25} {vgg_acc:<12.4f} {rn_acc:<12.4f} {winner}")

print("""
\nCONCLUSIONS:
1. ResNet18 typically trains faster than VGG16 due to fewer parameters and residual connections.
2. ResNet's skip connections help with gradient flow, often leading to better convergence.
3. VGG16 has more parameters, which can be beneficial with larger datasets but risks overfitting on smaller medical datasets.
4. Both architectures benefit significantly from fine-tuning on medical images due to the domain gap with ImageNet.
5. For BloodMNIST (17k images), ResNet18 often provides a better speed/accuracy trade-off.
""")

# %%
# ---- Save All Models ----
os.makedirs('../models', exist_ok=True)
# (Model saving would be done after each strategy above in practice)
print("Models can be saved with: torch.save(model.state_dict(), '../models/model_name.pth')")