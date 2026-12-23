# `scripts/` — Pipeline, Training & Evaluation Scripts

This directory contains the end-to-end scripts for downloading the dataset, building stratified splits, training all 16 model configurations, generating combined comparison plots, verifying saved checkpoints, and running degradation robustness and out-of-distribution (OOD) evaluations.

Run all commands below from the repository root (`ai-vs-real-image-classifier/`) with your virtual environment active.

## Files

### Core Data & Training Pipeline
* **`download_data.py`** — Downloads the Kaggle AI vs. Real Images dataset (`rhythmghai/ai-vs-real-images-dataset`) via `kagglehub` and copies its contents into `../dataset/raw/`.
* **`make_splits.py`** — Walks `../dataset/raw/`, creates a deterministic 70/15/15 stratified train/val/test split (`seed=42`) grouped by both class label and semantic category (`animals`, `city`, `food`, `nature`, `people`), copies images into `../dataset/splits/<split>/<label>/`, and writes `metadata.csv`.
* **`train.py`** — Trains any backbone from `models/classifier.py` using the shared `DataLoader` pipeline in `src/dataset.py`. Supports Stage 1 frozen feature extraction, optional Stage 2 full-backbone fine-tuning, and unweighted vs. inverse class-frequency weighted cross-entropy loss. Saves `best_model.pt`, `history.csv`, `test_metrics.json`, `category_metrics.csv`, `training_curves.png`, `confusion_matrix.png`, and `category_f1.png` under `outputs/<run_name>/`.
* **`combine_plots.py`** — Combines individual model plots across all 4 architectures (`resnet18`, `resnet50`, `mobilenet_v2`, `efficientnet_b0`) into 12 side-by-side 2×2 comparison grids (3 plot types × 4 experimental conditions) inside `outputs/Combined Output Images/`.

### Checkpoint Verification, Degradation & OOD Evaluation
* **`check_outputs.py`** — Scans the unzipped `outputs/` directory for the 16 expected runs (4 architectures × 2 stages × 2 loss settings, `seed=42`), verifies that each run contains `best_model.pt` and `test_metrics.json`, and saves a summary table to `outputs/ood_results/inventory.csv`.
* **`prepare_ood.py`** — Samples 50 paired real photographs and FLUX.1-schnell synthetic images (10 pairs per semantic category, `seed=42`) from Hugging Face (`Shanmuk4622/ai-detection-dataset-v2`), resizes them to 224×224 RGB bilinearly, checks for duplicate pixel hashes, saves the dataset to `../dataset/ood/`, and copies review files (`metadata.csv`, `source.txt`, `preview.jpg`) to `outputs/ood_results/`.
* **`evaluate_ood.py`** — Evaluates all 16 trained checkpoints zero-shot on `../dataset/ood/` and writes `ood_summary_metrics.csv`, `ood_per_image_predictions.csv`, cross-generator comparison bar charts, and confusion matrices to `outputs/ood_results/`.
* **`evaluate_degradation.py`** — Evaluates all 16 trained checkpoints on the held-out 150-image test split across 10 conditions (original clean, JPEG Q=90/60/30, Gaussian blur r=1/2/4 px, and downscale-upscale resolution 112/56/28 px) applied after 224×224 resizing and before normalization. Exports `experiment_config.json`, `summary_metrics.csv`, `per_image_predictions.csv.gz`, and 4 robustness line-plot grids to `outputs/degradation_results/`.

## Quick Usage Reference

```bash
# 1. Download dataset and create stratified splits
python scripts/download_data.py
python scripts/make_splits.py

# 2. Train a model (example: Stage 2 fine-tuned unweighted ResNet18)
python -m scripts.train --model resnet18 --epochs 10 --unfreeze_epochs 5 --batch_size 16 --no_class_weights

# 3. Build 2x2 combined comparison grids from outputs/
python -m scripts.combine_plots

# 4. Verify all 16 saved runs inside outputs/
python -m scripts.check_outputs

# 5. Prepare and evaluate the FLUX.1-schnell OOD benchmark
python -m scripts.prepare_ood
python -m scripts.evaluate_ood

# 6. Run the 10-condition image degradation stress-test
python -m scripts.evaluate_degradation