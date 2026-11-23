# CS470 — AI vs. Real Image Classifier

A team project for **CS470 (Artificial Intelligence)** 
Building a binary image classifier (`real` vs. `ai_generated`) using PyTorch and transfer learning across 
multiple pretrained `torchvision` architectures (e.g., ResNet18, MobileNetV2, ResNet50, EfficientNet-B0).

## Dataset Overview
- **Source:** Kaggle dataset (`rhythmghai/ai-vs-real-images-dataset`), consisting of **995 total images** 
  across **2 classes** (`real`, `ai_generated`) and **5 categories** (`animals`, `city`, `food`, `nature`, `people`).
- **Storage Convention:** Raw images and split datasets are **not** committed to Git. Instead, scripts place data in 
  a sibling `dataset/` directory outside this repository (`../dataset/`):

```text
<parent-folder>/                  # e.g., CS470/
├── ai-vs-real-image-classifier/  # This Git repository
└── dataset/                      # Created automatically (ignored by Git)
    ├── raw/
    └── splits/
        ├── train/
        ├── val/
        ├── test/
        └── metadata.csv
```

## Repository Structure

```text
ai-vs-real-image-classifier/
├── README.md
├── requirements.txt
├── models/
│   └── __init__.py                 # Model definitions / builders go here
├── scripts/
│   ├── download_data.py            # Downloads Kaggle dataset into ../dataset/raw
│   └── make_splits.py              # Builds stratified train/val/test splits + metadata.csv
└── src/
    ├── __init__.py
    └── dataset.py                  # PyTorch Dataset, transforms, and DataLoader helpers
```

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
Run the split script to generate stratified `train` (696), `val` (149), and `test` (150) splits along with `metadata.csv` 
in `../dataset/splits`:

```bash
python scripts/make_splits.py
```

### 5. Verify the DataLoader
Test that `src/dataset.py` loads image batches, labels, and category names cleanly:

```bash
python -m src.dataset
```

## Working on Models & Training
- **Shared Data Pipeline:** Import `create_dataloaders` or `AIvsRealDataset` from `src.dataset` rather than hardcoding 
  paths or duplicating split/loading logic.
- **Model Implementations:** Add your model architecture or wrapper code inside `models/` so teammates can compare 
  architectures cleanly.
- **Git Hygiene:** Keep large datasets, model checkpoints/weights, and heavy generated artifacts out of regular Git commits 
  (use `.gitignore` or local/shared storage as agreed by the team).
