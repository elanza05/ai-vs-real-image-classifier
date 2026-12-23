"""
==============================================================================
CS470 - AI vs. Real Image Classifier | Dataset Downloader (scripts/download_data.py)
==============================================================================
Author / Edited by: Evan Lanza

What this file does:
    Downloads the Kaggle AI vs. Real Images dataset (`rhythmghai/ai-vs-real-images-dataset`)
    via `kagglehub` into the local Kaggle cache and copies its contents into
    `../dataset/raw/` relative to this repository root.
==============================================================================
"""

from pathlib import Path
import shutil
import kagglehub

# 1. Dynamically locate the repo root and its parent directory
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATASET_RAW_DIR = REPO_ROOT.parent / "dataset" / "raw"

# Main download function: fetches from Kaggle cache and copies into ../dataset/raw
def download_dataset() -> None:
    DATASET_RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Target directory: {DATASET_RAW_DIR}")

    # 2. Download via kagglehub (caches locally and returns the downloaded path)
    cached_path = Path(kagglehub.dataset_download("rhythmghai/ai-vs-real-images-dataset"))
    print(f"Downloaded to Kaggle cache: {cached_path}")

    # 3. Copy contents into ../dataset/raw relative to the repo
    for item in cached_path.iterdir():
        destination = DATASET_RAW_DIR / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(item, destination)

    print("Dataset ready!")

# Entry point when run directly from the command line
if __name__ == "__main__":
    download_dataset()