"""
src/dataset.py
--------------
PyTorch dataset and DataLoader pipeline for the AI vs. Real Image Classifier.
Reads the pre-generated stratified splits from ../dataset/splits/metadata.csv,
loads images on demand with PIL, applies ImageNet normalization (plus optional
data augmentation for training), and returns (image, label, category) batches
for training, validation, and testing.

Author / Edited by: Evan Lanza
"""

from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Resolve repository paths and default split directory
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_SPLITS_DIR = REPO_ROOT.parent / "dataset" / "splits"

# Standard ImageNet normalization expected by pretrained torchvision backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Binary class mapping used across all training and evaluation scripts
LABEL_TO_IDX = {
    "real": 0,
    "ai_generated": 1,
}


# Build separate image transform pipelines for training (augmented) and eval (clean)
def get_transforms(image_size: int = 224):
    """Returns (train_transform, eval_transform) for pretrained torchvision models."""
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


# Custom PyTorch Dataset that loads split images and metadata rows on demand
class AIvsRealDataset(Dataset):
    def __init__(self, splits_dir: Path, split: str, transform=None):
        self.splits_dir = Path(splits_dir)
        self.split = split
        self.transform = transform

        meta_path = self.splits_dir / "metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.csv not found at {meta_path}")

        df = pd.read_csv(meta_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No rows found for split='{split}' in {meta_path}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.splits_dir / row["rel_path"]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(LABEL_TO_IDX[row["label"]], dtype=torch.long)
        category = row["category"]
        return image, label, category


# Factory function to instantiate train, validation, and test DataLoaders
def create_dataloaders(
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 0,
):
    train_tf, eval_tf = get_transforms(image_size=image_size)

    train_ds = AIvsRealDataset(splits_dir, split="train", transform=train_tf)
    val_ds = AIvsRealDataset(splits_dir, split="val", transform=eval_tf)
    test_ds = AIvsRealDataset(splits_dir, split="test", transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader


# Quick standalone sanity check to verify batch shapes and sample metadata
if __name__ == "__main__":
    train_loader, val_loader, test_loader = create_dataloaders(batch_size=16)
    images, labels, categories = next(iter(train_loader))
    print("Batch images shape:", images.shape)
    print("Batch labels shape:", labels.shape)
    print("Sample categories:", categories[:5])