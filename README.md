# TP3 – Transfer Learning for Blood Cell Classification

This repository contains the solutions for the Deep Learning TP3 exercises.

## Objectives
- Load and adapt pre-trained VGG16 & ResNet for medical image classification
- Apply two transfer learning modes: **Feature Extraction** and **Fine-Tuning**
- Master progressive layer unfreezing to optimize performance
- Compare VGG16 vs ResNet architectures
- Work with BloodMNIST (8 classes, 224×224 blood cell microscopy images)

## Dataset: BloodMNIST
- 17,092 total images (Train: 11,959 | Val: 1,712 | Test: 3,421)
- 8 classes: Basophil, Eosinophil, Erythroblast, Immature Granulocyte,
  Lymphocyte, Monocyte, Neutrophil, Platelet

## Structure
- `exo1/` – Dataset loading and exploration
- `exo2/` – VGG16 Feature Extraction mode
- `exo3_6/` – Training, Fine-Tuning Levels 1 & 2, Analysis & Visualization
- `exo7/` – ResNet experiments (same pipeline)

## Installation
```bash
pip install -r requirements.txt
```

## Transfer Learning Strategies

| Strategy | Description | Learning Rate |
|----------|-------------|-----------------|
| Feature Extraction | Freeze all conv layers, train only new classifier | 0.001 |
| Fine-Tuning L1 | Unfreeze last conv block | 0.0001 |
| Fine-Tuning L2 | Unfreeze last 2 conv blocks | 0.00001 |