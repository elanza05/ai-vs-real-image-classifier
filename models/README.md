# `models/` — Shared Model Builder

This directory contains the unified PyTorch model factory used across all training, degradation, and out-of-distribution (OOD) evaluation scripts in this project.

## Files

* **`classifier.py`** — Defines `build_classifier(...)`, which loads a `torchvision` CNN backbone and replaces its final classification layer with `nn.Dropout(p=dropout)` followed by a 2-class `nn.Linear` head (`real`: `0`, `ai_generated`: `1`).
  * Supports four architectures behind one consistent interface: `resnet18` (~11.2M params), `resnet50` (~23.5M params), `mobilenet_v2` (~2.2M params), and `efficientnet_b0` (~4.0M params).
  * Uses `freeze_backbone=True` for Stage 1 (frozen feature extraction) and `freeze_backbone=False` for Stage 2 (full-backbone fine-tuning).
  * Supports `pretrained=False` for loading saved `best_model.pt` checkpoints without re-downloading ImageNet weights (used during OOD evaluation).
* **`__init__.py`** — Marks `models/` as a Python package so scripts can import the builder cleanly (e.g., `from models.classifier import build_classifier`).

## Usage Example

```python
from models.classifier import build_classifier

model = build_classifier(
    model_name="resnet18",
    num_classes=2,
    freeze_backbone=True,
    dropout=0.3,
    pretrained=True,
)