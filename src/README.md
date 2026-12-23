# `src/` — Shared Data Pipeline

This directory contains the reusable PyTorch dataset and `DataLoader` pipeline shared across all training and evaluation scripts in this project[cite: 2].

## Files

* **`dataset.py`** — Defines `AIvsRealDataset`, image preprocessing/augmentation transforms (`get_transforms`), and the `create_dataloaders` factory function[cite: 2, 6].
  * Reads the stratified splits from `../dataset/splits/metadata.csv` (696 train / 149 val / 150 test)[cite: 1, 2].
  * Maps labels to integers (`real`: `0`, `ai_generated`: `1`) and preserves the semantic `category` (`animals`, `city`, `food`, `nature`, `people`) for per-category error analysis[cite: 2].
  * Applies ImageNet channel normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) to both training and evaluation splits, with on-the-fly random horizontal flips, slight rotations, and color jitter applied to the training split only[cite: 1, 12].
* **`__init__.py`** — Marks `src/` as a Python package so modules can be imported cleanly (e.g., `from src.dataset import get_transforms` or `create_dataloaders`)[cite: 2, 11].

## Quick Verification

From the repository root with your virtual environment active, run:

```bash
python -m src.dataset