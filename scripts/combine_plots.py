from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs"
SAVE_DIR = OUT_DIR / "Combined Output Images"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# Exact model folder prefixes -> display titles
MODELS = [
    ("resnet18", "ResNet18"),
    ("resnet50", "ResNet50"),
    ("mobilenet_v2", "MobileNetV2"),
    ("efficientnet_b0", "EfficientNet-B0"),
]

# All 4 experimental conditions (stage + loss weighting)
CONDITIONS = [
    ("frozen10_unweighted", "Stage 1: Frozen (10 Epochs), Unweighted"),
    ("frozen10_weighted", "Stage 1: Frozen (10 Epochs), Class-Weighted"),
    ("frozen10_ft5_unweighted", "Stage 2: Frozen (10) + Fine-Tuned (5), Unweighted"),
    ("frozen10_ft5_weighted", "Stage 2: Frozen (10) + Fine-Tuned (5), Class-Weighted"),
]

# All 3 plot types to combine
PLOT_TYPES = [
    ("category_f1.png", "Per-Category F1 & Accuracy", "category_f1"),
    ("confusion_matrix.png", "Test-Set Confusion Matrices", "confusion_matrix"),
    ("training_curves.png", "Training Curves (Loss & Macro F1)", "training_curves"),
]


def build_grid(condition_tag: str, condition_title: str, filename: str, plot_title: str, out_prefix: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{plot_title} — {condition_title}", fontsize=16, fontweight="bold")

    missing = []
    for ax, (model_key, model_label) in zip(axes.flat, MODELS):
        img_path = OUT_DIR / f"{model_key}_{condition_tag}_seed{SEED}" / filename
        if not img_path.exists():
            missing.append(str(img_path))
            ax.text(0.5, 0.5, f"Missing:\n{img_path.parent.name}/{filename}", ha="center", va="center")
            ax.set_title(model_label, fontsize=13, fontweight="bold", pad=6)
            ax.axis("off")
            continue

        img = Image.open(img_path)
        ax.imshow(img)
        ax.set_title(model_label, fontsize=13, fontweight="bold", pad=6)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = SAVE_DIR / f"{out_prefix}_{condition_tag}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    if missing:
        print(f"[PARTIAL] Saved {save_path} (missing {len(missing)} file(s): {missing})")
    else:
        print(f"[OK] Saved {save_path}")


def main() -> None:
    print(f"Generating 12 combined 2x2 grids in: {SAVE_DIR}\n")
    for condition_tag, condition_title in CONDITIONS:
        for filename, plot_title, out_prefix in PLOT_TYPES:
            build_grid(condition_tag, condition_title, filename, plot_title, out_prefix)
    print("\nDone!")


if __name__ == "__main__":
    main()
