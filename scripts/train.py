"""
==============================================================================
CS470 - AI vs. Real Image Classifier | Training & Evaluation (scripts/train.py)
==============================================================================
Author / Edited by: Evan Lanza

What this file does:
    Trains any architecture from `models/classifier.py` using the shared
    DataLoaders in `src/dataset.py`, accounts for the ~3:1 class imbalance via
    class-weighted CrossEntropyLoss, evaluates on the held-out test set, and
    exports metrics + visual plots to `outputs/<run_name>/`.

Example Usage (from repo root):
    # 1. Fast frozen-backbone baseline on CPU (~1-2 mins for ResNet18):
    python -m scripts.train --model resnet18 --epochs 10 --batch_size 16

    # 2. Two-stage transfer learning (10 frozen epochs + 5 fine-tuned epochs):
    python -m scripts.train --model resnet18 --epochs 10 --unfreeze_epochs 5

    # 3. Compare another architecture:
    python -m scripts.train --model mobilenet_v2 --epochs 10 --batch_size 16
==============================================================================
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from models.classifier import build_classifier
from src.dataset import DEFAULT_SPLITS_DIR, create_dataloaders

# Resolve repository root and default outputs directory
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"


# Auto-select CUDA GPU, Apple Silicon MPS, or CPU
def get_device() -> torch.device:
    """Selects CUDA, Apple Silicon MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Fix PyTorch and NumPy random seeds for reproducible runs
def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Calculate inverse-frequency class weights from the training split metadata
def compute_class_weights(splits_dir: Path, device: torch.device) -> torch.Tensor:
    """Computes inverse-frequency class weights from the train split (~3:1 imbalance)."""
    df = pd.read_csv(splits_dir / "metadata.csv")
    train_df = df[df["split"] == "train"]
    n_real = (train_df["label"] == "real").sum()
    n_ai = (train_df["label"] == "ai_generated").sum()
    total = n_real + n_ai

    # Weight = total / (2 * class_count) so both classes contribute equally
    w_real = total / (2.0 * n_real)
    w_ai = total / (2.0 * n_ai)
    weights = torch.tensor([w_real, w_ai], dtype=torch.float32, device=device)
    print(f"Train counts -> real: {n_real}, ai_generated: {n_ai} | Loss weights: [{w_real:.3f}, {w_ai:.3f}]")
    return weights


# Execute one full training or evaluation pass and compute classification metrics
def run_epoch(model, loader, criterion, optimizer, device, is_train: bool):
    """Runs one full pass over a DataLoader and returns loss + predictions."""
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_labels, all_preds, all_probs, all_cats = [], [], [], []

    desc = "Train" if is_train else "Eval "
    pbar = tqdm(loader, desc=desc, leave=False)

    with torch.set_grad_enabled(is_train):
        for images, labels, categories in pbar:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            running_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())
            all_cats.extend(categories)

    avg_loss = running_loss / len(loader.dataset)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    metrics = {
        "loss": avg_loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "ai_f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "ai_precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "ai_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }
    return metrics, y_true, y_pred, y_prob, all_cats


# Plot side-by-side training/validation loss and Macro F1 curves
def save_training_curves(history_df: pd.DataFrame, out_dir: Path, model_name: str, unfreeze_epoch: int | None):
    """Saves Loss vs. Epochs and Macro F1 vs. Epochs side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # 1. Loss vs Epochs
    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Val Loss")
    if unfreeze_epoch is not None:
        axes[0].axvline(unfreeze_epoch, color="gray", linestyle="--", label="Backbone Unfrozen")
    axes[0].set_title(f"{model_name} — Loss vs. Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Macro F1 vs Epochs
    axes[1].plot(history_df["epoch"], history_df["train_macro_f1"], marker="o", label="Train Macro F1")
    axes[1].plot(history_df["epoch"], history_df["val_macro_f1"], marker="s", label="Val Macro F1")
    if unfreeze_epoch is not None:
        axes[1].axvline(unfreeze_epoch, color="gray", linestyle="--", label="Backbone Unfrozen")
    axes[1].set_title(f"{model_name} — Macro F1 vs. Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1 Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=200)
    plt.close()


# Generate and save the normalized test-set confusion matrix heatmap
def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_dir: Path, model_name: str):
    """Saves a test-set confusion matrix showing both raw counts and row percentages."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=["Real (0)", "AI Generated (1)"],
        yticklabels=["Real (0)", "AI Generated (1)"],
    )
    plt.title(f"{model_name} — Test Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=200)
    plt.close()


# Export per-category test Accuracy and Macro F1 as CSV and grouped bar chart
def save_category_breakdown(y_true: np.ndarray, y_pred: np.ndarray, categories: list[str], out_dir: Path, model_name: str):
    """Saves per-category Macro F1 and Accuracy bar chart on the test set."""
    df_eval = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "category": categories})
    rows = []
    for cat, group in df_eval.groupby("category"):
        rows.append({
            "category": cat,
            "Macro F1": f1_score(group["y_true"], group["y_pred"], average="macro", zero_division=0),
            "Accuracy": accuracy_score(group["y_true"], group["y_pred"]),
        })
    cat_df = pd.DataFrame(rows).sort_values("category")
    cat_df.to_csv(out_dir / "category_metrics.csv", index=False)

    melted = cat_df.melt(id_vars="category", var_name="Metric", value_name="Score")
    plt.figure(figsize=(8, 4.8))
    ax = sns.barplot(data=melted, x="category", y="Score", hue="Metric")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{model_name} — Test Performance by Image Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(out_dir / "category_f1.png", dpi=200)
    plt.close()


# CLI entry point: parse arguments, run training stages, save best checkpoint and test artifacts
def main():
    parser = argparse.ArgumentParser(description="Train and evaluate an AI vs. Real image classifier.")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet50", "mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=10, help="Epochs with frozen backbone (Stage 1)")
    parser.add_argument("--unfreeze_epochs", type=int, default=0, help="Optional Stage 2 fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="16 is safe and fast on 8GB RAM CPU")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Stage 1 head training")
    parser.add_argument("--unfreeze_lr", type=float, default=1e-4, help="Lower LR for Stage 2 fine-tuning")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_class_weights", action="store_true", help="Disable inverse class weights for ablation study")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    stage_tag = f"frozen{args.epochs}" + (f"_ft{args.unfreeze_epochs}" if args.unfreeze_epochs > 0 else "")
    weight_tag = "unweighted" if args.no_class_weights else "weighted"
    run_name = f"{args.model}_{stage_tag}_{weight_tag}_seed{args.seed}"
    out_dir = DEFAULT_OUTPUT_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving artifacts to: {out_dir}")

    # Load train, validation, and test DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(
        splits_dir=DEFAULT_SPLITS_DIR,
        batch_size=args.batch_size,
        num_workers=0,
    )

    # Build model backbone (frozen initially), loss function, and AdamW optimizer
    model = build_classifier(
        model_name=args.model,
        num_classes=2,
        freeze_backbone=True,
        dropout=args.dropout,
    ).to(device)

    weights = None if args.no_class_weights else compute_class_weights(DEFAULT_SPLITS_DIR, device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_ckpt_path = out_dir / "best_model.pt"
    history = []
    total_epochs = args.epochs + args.unfreeze_epochs
    unfreeze_epoch_marker = args.epochs + 1 if args.unfreeze_epochs > 0 else None

    # Main training loop across Stage 1 (frozen) and optional Stage 2 (unfrozen fine-tuning)
    for epoch in range(1, total_epochs + 1):
        # Transition to Stage 2 fine-tuning if requested
        if args.unfreeze_epochs > 0 and epoch == args.epochs + 1:
            print(f"\n--- Unfreezing full backbone for Stage 2 fine-tuning (lr={args.unfreeze_lr}) ---")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.unfreeze_lr, weight_decay=1e-4)

        train_metrics, _, _, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        val_metrics, _, _, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, is_train=False)

        row = {
            "epoch": epoch,
            "stage": "frozen" if epoch <= args.epochs else "finetune",
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_acc": train_metrics["accuracy"],
            "val_acc": val_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_ai_f1": val_metrics["ai_f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
        history.append(row)

        saved_flag = ""
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), best_ckpt_path)
            saved_flag = " [SAVED BEST]"

        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} | "
            f"Train Loss: {train_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.3f} | Val Macro F1: {val_metrics['macro_f1']:.3f} | "
            f"Val AUC: {val_metrics['roc_auc']:.3f}{saved_flag}"
        )

    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "history.csv", index=False)

    # Final evaluation on held-out test set using the best validation checkpoint
    print("\nLoading best validation checkpoint for final test evaluation...")
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    test_metrics, y_true, y_pred, y_prob, test_cats = run_epoch(
        model, test_loader, criterion, optimizer, device, is_train=False
    )

    print("\n=== Final Test Set Results ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    save_training_curves(history_df, out_dir, args.model, unfreeze_epoch_marker)
    save_confusion_matrix(y_true, y_pred, out_dir, args.model)
    save_category_breakdown(y_true, y_pred, test_cats, out_dir, args.model)
    print(f"\nPlots saved to {out_dir}/ (training_curves.png, confusion_matrix.png, category_f1.png)")


if __name__ == "__main__":
    main()