# CS470 — AI vs. Real Image Classifier

A team project for **CS470 (Artificial Intelligence)** building and evaluating a binary image classifier (`real` vs. `ai_generated`) using PyTorch and transfer learning across four pretrained `torchvision` architectures (**ResNet18**, **ResNet50**, **MobileNetV2**, and **EfficientNet-B0**).

## Authors & Contributions
- **Evan Lanza** — Led the overall project, including repository architecture and setup, the core data and model-building pipelines (`src/dataset.py`, `models/classifier.py`, `scripts/download_data.py`, `scripts/make_splits.py`, `scripts/train.py`, and `scripts/combine_plots.py`), execution of the full 16-run in-distribution training matrix across all four architectures, final integration and refactoring of all evaluation scripts into a reproducible repository layout, the full written report, documentation, and `README` files.
- **Walid ELMellouki** — Developed and executed the out-of-distribution (OOD) dataset preparation and cross-generator evaluation pipeline (`scripts/prepare_ood.py`, `scripts/evaluate_ood.py`, and `scripts/check_outputs.py`) and added the `pretrained` flag to `models/classifier.py`.
- **Syed H. Kazmi** — Developed and executed the 10-condition image degradation stress-testing pipeline (`scripts/evaluate_degradation.py`) and generated the corresponding robustness metrics and plots.

## Final Report
The complete IEEE-style project report is included directly in this repository: **[AI_vs_Real_Image_Classification_Report.pdf](AI_vs_Real_Image_Classification_Report.pdf)**.

## Dataset Attribution & Licensing
This repository does **not** redistribute raw images or trained model weights. Users download datasets directly from their original sources and are responsible for complying with each source's license and terms of use:

* **In-Distribution Dataset:** R. Ghai, “AI vs. Real Images Dataset,” Kaggle, distributed under **CC BY-NC-SA 4.0**. Accessed: Dec. 22, 2026. [Online]. Available: https://www.kaggle.com/datasets/rhythmghai/ai-vs-real-images-dataset
* **Out-of-Distribution (OOD) Dataset:** Shanmuk4622, “ai-detection-dataset-v2,” Hugging Face. Accessed: Dec. 22, 2026. [Online]. Available: https://huggingface.co/datasets/Shanmuk4622/ai-detection-dataset-v2 (Real COCO/ImageNet photos paired with FLUX.1-schnell synthetic images; used for non-commercial academic research. See the Hugging Face dataset card and underlying source terms for licensing details.)

## Dataset Overview
- **Source (In-Distribution):** Kaggle dataset (`rhythmghai/ai-vs-real-images-dataset`), consisting of **995 total images** (**745 `real`**, **250 `ai_generated`**, ~3:1 class imbalance) across **5 categories** (`animals`, `city`, `food`, `nature`, `people`).
- **Source (Out-of-Distribution):** 100 paired images (50 real photographs and 50 FLUX.1-schnell synthetic images, 10 pairs per category, `seed=42`) sampled from Hugging Face (`Shanmuk4622/ai-detection-dataset-v2`) via `scripts/prepare_ood.py`.
- **Storage Convention:** Raw images, split datasets, OOD images, and generated outputs/checkpoints are **not** committed to Git. Instead, scripts place data in a sibling `dataset/` directory outside this repository (`../dataset/`), and all checkpoints/results are written locally under `outputs/`:

```text
<parent-folder>/                  # e.g., CS470/
├── ai-vs-real-image-classifier/  # This Git repository
└── dataset/                      # Created automatically (ignored by Git)
    ├── raw/
    ├── splits/
    │   ├── train/
    │   ├── val/
    │   ├── test/
    │   └── metadata.csv
    └── ood/                      # Created by scripts/prepare_ood.py
        ├── real/
        ├── flux_schnell/
        └── metadata.csv
```

## Repository Structure

```text
ai-vs-real-image-classifier/
├── README.md
├── requirements.txt
├── models/
│   ├── README.md
│   ├── __init__.py
│   └── classifier.py               # Unified torchvision CNN builder (frozen / fine-tuned)
├── scripts/
│   ├── README.md
│   ├── download_data.py            # Downloads Kaggle dataset into ../dataset/raw
│   ├── make_splits.py              # Builds stratified 70/15/15 splits + metadata.csv
│   ├── train.py                    # Trains & evaluates any model/stage/loss config
│   ├── combine_plots.py            # Builds 12 side-by-side 2x2 comparison grids
│   ├── check_outputs.py            # Verifies all 16 saved runs inside outputs/
│   ├── prepare_ood.py              # Builds ../dataset/ood (50 real + 50 FLUX.1-schnell)
│   ├── evaluate_ood.py             # Zero-shot OOD evaluation across all 16 checkpoints
│   └── evaluate_degradation.py     # 10-condition JPEG/blur/resolution stress-test
└── src/
    ├── README.md
    ├── __init__.py
    └── dataset.py                  # PyTorch Dataset, transforms, and DataLoader helpers
```

*(Each subdirectory — `src/`, `models/`, and `scripts/` — also contains its own `README.md` with more granular documentation.)*

## Getting Started (Step-by-Step)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd ai-vs-real-image-classifier
```

### 2. Set Up Your Conda Environment & Dependencies
Activate your `ai` Miniconda environment, confirm you are using its `pip`, and install the required packages:

```bash
conda activate ai
which pip
pip install -r requirements.txt
```

### 3. Download the Dataset
Run the download script from the repository root. It automatically places the files in `../dataset/raw`:

```bash
python scripts/download_data.py
```

### 4. Create Train / Validation / Test Splits
Run the split script to generate stratified `train` (696), `val` (149), and `test` (150) splits along with `metadata.csv` in `../dataset/splits`:

```bash
python scripts/make_splits.py
```

### 5. Verify the DataLoader & Model Builder
Test that `src/dataset.py` loads image batches, labels, and category names cleanly, and verify that `models/classifier.py` builds properly:

```bash
python -m src.dataset
python -m models.classifier
```

### 6. Train Models
Use `scripts/train.py` to train any supported architecture (`resnet18`, `resnet50`, `mobilenet_v2`, `efficientnet_b0`). Each run saves `best_model.pt`, `history.csv`, `test_metrics.json`, `category_metrics.csv`, and plots under `outputs/<run_name>/`:

```bash
# Fast frozen-backbone baseline (Stage 1, weighted)
python -m scripts.train --model resnet18 --epochs 10 --batch_size 16

# Two-stage transfer learning (10 frozen + 5 fine-tuned epochs, unweighted)
python -m scripts.train --model resnet18 --epochs 10 --unfreeze_epochs 5 --batch_size 16 --no_class_weights
```

### 7. Combine Comparison Plots
Once the 16 runs (4 architectures × 2 stages × 2 loss settings, `seed=42`) are in `outputs/`, generate the 12 side-by-side 2×2 grids in `outputs/Combined Output Images/`:

```bash
python -m scripts.combine_plots
```

### 8. Verify Saved Checkpoints
Check that all 16 expected runs exist in `outputs/` with both `best_model.pt` and `test_metrics.json`. This saves a summary table to `outputs/ood_results/inventory.csv`:

```bash
python -m scripts.check_outputs
```

### 9. Prepare & Run Out-of-Distribution (OOD) Evaluation
Sample the 50 real / 50 FLUX.1-schnell benchmark into `../dataset/ood/`, then evaluate all 16 saved checkpoints zero-shot (results saved to `outputs/ood_results/`):

```bash
python -m scripts.prepare_ood
python -m scripts.evaluate_ood
```

### 10. Run Image Degradation Stress-Testing
Evaluate all 16 saved checkpoints on the held-out 150-image test split across 10 conditions (original, JPEG Q=90/60/30, Gaussian blur r=1/2/4 px, resolution 112/56/28 px). Results and plots are saved to `outputs/degradation_results/`:

```bash
python -m scripts.evaluate_degradation
```

## Working on Models & Training
- **Shared Data Pipeline:** Import `create_dataloaders`, `get_transforms`, or `AIvsRealDataset` from `src.dataset` rather than hardcoding paths or duplicating split/loading logic.
- **Model Implementations:** Use `build_classifier` from `models.classifier` so every script shares the same architecture interface (`pretrained=True` for training, `pretrained=False` when loading saved checkpoints).
- **Git Hygiene:** Keep large datasets (`../dataset/`), model checkpoints/weights (`*.pt`), and heavy generated artifacts (`outputs/`) out of regular Git commits via `.gitignore`.