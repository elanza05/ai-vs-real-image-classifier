"""
==============================================================================
CS470 - AI vs. Real Image Classifier | Stratified Split Builder (scripts/make_splits.py)
==============================================================================
Author / Edited by: Evan Lanza

What this file does:
    Walks the raw Kaggle image folders in `../dataset/raw/`, builds a
    deterministic 70/15/15 stratified train/val/test split (seed=42) grouped
    by both label and semantic category, copies the images into
    `../dataset/splits/<split>/<label>/`, and writes `metadata.csv`.
==============================================================================
"""

from pathlib import Path
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Resolve repository and sibling dataset paths plus split configuration
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATASET_DIR = REPO_ROOT.parent / "dataset"

RAW_DIR = DATASET_DIR / "raw"
SPLITS_DIR = DATASET_DIR / "splits"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
RANDOM_SEED = 42


# Scan raw class/category directories and build a DataFrame with unique filenames
def collect_images(raw_root: Path) -> pd.DataFrame:
    class_map = {
        "Ai_generated_dataset": "ai_generated",
        "real_dataset": "real",
    }
    records = []

    for raw_class_name, label in class_map.items():
        class_dir = raw_root / raw_class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected directory not found: {class_dir}")

        for category_dir in sorted(class_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            category = category_dir.name

            for img_path in sorted(category_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    # Prefix with source/category to avoid filename collisions (e.g., image.png)
                    unique_name = f"{label}_{category}_{img_path.name}"
                    records.append(
                        {
                            "src_path": img_path,
                            "label": label,
                            "category": category,
                            "strata": f"{label}_{category}",
                            "filename": unique_name,
                        }
                    )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No images found under {raw_root}")
    return df


# Perform two-step stratified split, copy images into split folders, and export metadata.csv
def make_splits(
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    clean_existing: bool = True,
) -> None:
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, (
        "Split ratios must sum to 1.0"
    )

    if clean_existing and SPLITS_DIR.exists():
        shutil.rmtree(SPLITS_DIR)

    df = collect_images(RAW_DIR)

    # First split: train vs. temp (val + test), stratified by label + category
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=RANDOM_SEED,
        stratify=df["strata"],
    )

    # Second split: val vs. test from temp
    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=RANDOM_SEED,
        stratify=temp_df["strata"],
    )

    split_frames = {
        "train": train_df.copy(),
        "val": val_df.copy(),
        "test": test_df.copy(),
    }

    # Copy images into train/val/test folders and record metadata rows
    metadata_rows = []
    for split_name, split_df in split_frames.items():
        for _, row in split_df.iterrows():
            dest_dir = SPLITS_DIR / split_name / row["label"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / row["filename"]
            shutil.copy2(row["src_path"], dest_path)

            metadata_rows.append(
                {
                    "filename": row["filename"],
                    "split": split_name,
                    "label": row["label"],
                    "category": row["category"],
                    "rel_path": str(dest_path.relative_to(SPLITS_DIR)),
                }
            )

    meta_df = pd.DataFrame(metadata_rows)
    meta_path = SPLITS_DIR / "metadata.csv"
    meta_df.to_csv(meta_path, index=False)

    print(f"Total images processed: {len(meta_df)}")
    print("\nCounts by split and label:")
    print(pd.crosstab(meta_df["split"], meta_df["label"], margins=True))
    print("\nCounts by split and category:")
    print(pd.crosstab(meta_df["split"], meta_df["category"], margins=True))
    print(f"\nSaved metadata to: {meta_path}")


# Entry point when run directly from the command line
if __name__ == "__main__":
    make_splits()