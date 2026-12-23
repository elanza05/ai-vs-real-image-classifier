"""
==============================================================================
CS470 - AI vs. Real Image Classifier | Degradation Robustness Evaluation (scripts/evaluate_degradation.py)
==============================================================================
Author: Syed H. Kazmi
Edited: Evan Lanza

What this file does:
    Evaluates all 16 trained checkpoints (4 architectures x 2 stages x 2 loss
    settings, seed=42) on the held-out 150-image original test split across
    10 image-quality conditions: clean original, JPEG compression (Q=90, 60,
    30), Gaussian blur (r=1, 2, 4 px), and downscale-upscale resolution
    reduction (112, 56, 28 px) applied after 224x224 resizing and before
    ImageNet normalization. Exports `experiment_config.json`,
    `summary_metrics.csv`, `per_image_predictions.csv.gz`, and 4 robustness
    line-plot grids to `outputs/degradation_results/`.

Note on edits:
    Refactored from the original zip-based workflow (reading checkpoints from
    an `outputs.zip` archive) to read directly from the unzipped `outputs/`
    directory for GitHub reproducibility. All edited sections are marked below.
==============================================================================
"""

import argparse
import hashlib
import io
import json
import platform
import re
import subprocess
import time
# === EDITED: Removed unused `zipfile` import ===
from pathlib import Path
# === END EDITED ===

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageFilter
import torch
import torchvision
from torchvision import transforms

# === EDITED: Updated import path to `scripts.check_outputs` ===
from scripts.check_outputs import index, baseline, RUNS
# === END EDITED ===
from models.classifier import build_classifier
from src.dataset import DEFAULT_SPLITS_DIR, get_transforms, LABEL_TO_IDX
from scripts.evaluate_ood import summarize

# 10 progressive evaluation conditions: (condition_name, kind, severity_value)
CONDITIONS = [
    ("original", "original", None),
    ("jpeg_q90", "jpeg", 90),
    ("jpeg_q60", "jpeg", 60),
    ("jpeg_q30", "jpeg", 30),
    ("blur_r1", "blur", 1),
    ("blur_r2", "blur", 2),
    ("blur_r4", "blur", 4),
    ("resolution_112", "resolution", 112),
    ("resolution_56", "resolution", 56),
    ("resolution_28", "resolution", 28),
]


# Apply a single isolated degradation to a 224x224 RGB PIL image
def degrade(image, kind, value):
    """Image is already the model's canonical 224x224 RGB input."""
    if kind == "original":
        return image
    if kind == "jpeg":
        with io.BytesIO() as stream:
            image.save(stream, format="JPEG", quality=value)
            stream.seek(0)
            with Image.open(stream) as decoded:
                return decoded.convert("RGB")
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=value))
    if kind == "resolution":
        size = image.size
        return image.resize(
            (value, value), Image.Resampling.BILINEAR
        ).resize(size, Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown degradation: {kind}")


# Load and validate the held-out test split rows from metadata.csv
def load_test(root, limit):
    metadata = root / "metadata.csv"
    df = pd.read_csv(metadata)
    required = {"split", "rel_path", "label", "category"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing metadata columns: {required - set(df.columns)}")
    df = df.loc[df["split"] == "test", ["rel_path", "label", "category"]].copy()
    if df.empty or set(df["label"]) != set(LABEL_TO_IDX):
        raise ValueError("Test split needs both real and ai_generated labels.")
    if df["rel_path"].isna().any() or df["rel_path"].duplicated().any():
        raise ValueError("Missing or duplicate test image paths.")
    if limit:
        df = pd.concat([
            group.sample(n=min(limit, len(group)), random_state=42)
            for _, group in df.groupby("label", sort=False)
        ]).sort_index()
    root = root.resolve()
    for rel in df["rel_path"]:
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"Missing or unsafe test image path: {rel}")
    return df.rename(columns={"label": "true_label"}).reset_index(drop=True)


# Run batched inference on the test split with the given degradation applied after resize
def predict(df, root, model, device, batch_size, kind, value):
    # Reuse the resize, tensor conversion and normalization from src.dataset.
    eval_tf = get_transforms(224)[1]
    resize = eval_tf.transforms[0]
    postprocess = transforms.Compose(eval_tf.transforms[1:])
    logits = []
    with torch.inference_mode():
        for start in range(0, len(df), batch_size):
            paths = df.rel_path.iloc[start:start + batch_size]
            images = []
            for rel in paths:
                with Image.open(root / rel) as im:
                    image = resize(im.convert("RGB"))
                    image = degrade(image, kind, value)
                    images.append(postprocess(image))
            batch = torch.stack(images).to(device)
            logits.append(model(batch).cpu())
    scores = torch.cat(logits)
    labels = torch.tensor(df.true_label.map(LABEL_TO_IDX).tolist())
    result = df.copy()
    result[["prob_real", "prob_ai"]] = scores.softmax(1).numpy()
    result["pred_label"] = np.where(scores.argmax(1).numpy(), "ai_generated", "real")
    result["nll"] = torch.nn.functional.cross_entropy(
        scores, labels, reduction="none"
    ).numpy()
    return result


# Generate 2x3 degradation robustness line-plot grids for each (stage, class_weights) pair
def plots(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tests = [
        ("JPEG quality", ["original", "jpeg_q90", "jpeg_q60", "jpeg_q30"],
         ["Clean", "90", "60", "30"]),
        ("Blur radius (px)", ["original", "blur_r1", "blur_r2", "blur_r4"],
         ["Clean", "1", "2", "4"]),
        ("Reduced side (px)", ["original", "resolution_112", "resolution_56", "resolution_28"],
         ["Clean", "112", "56", "28"]),
    ]
    for (stage, weights), sub in data.groupby(["stage", "class_weights"]):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True, layout="constrained")
        for i, (metric, label) in enumerate([("accuracy", "Accuracy (%)"), ("ai_recall", "AI recall (%)")]):
            for j, (title, order, ticklabels) in enumerate(tests):
                ax = axes[i, j]
                for model_name, rows in sub.groupby("model"):
                    values = rows.set_index("condition")[[metric]].reindex(order)[metric]
                    ax.plot(range(4), 100 * values, marker="o", label=model_name)
                ax.set_xticks(range(4), ticklabels)
                ax.set_ylim(0, 105)
                ax.set_title(title)
                ax.grid(axis="y", alpha=.25)
                if j == 0:
                    ax.set_ylabel(label)
        axes[0, 2].legend(fontsize=8)
        fig.suptitle(f"Degradation robustness: {stage}, {weights}")
        fname = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{stage}_{weights}")
        fig.savefig(out / f"robustness_{fname}.png", dpi=200)
        plt.close(fig)


# CLI entry point: validate inputs, run all 16 checkpoints x 10 conditions, and export results
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # === EDITED: Replaced required `archive` zip arg with optional `--outputs` directory ===
    parser.add_argument("--outputs", type=Path, default=Path("outputs"), help="Directory containing trained run folders")
    # === END EDITED ===
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--out", type=Path, default=Path("outputs/degradation_results"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit-per-class", type=int, default=0, help="Smoke test only; 0 means full split")
    parser.add_argument("--max-runs", type=int, default=0, help="Smoke test only; 0 means all runs")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit_per_class < 0 or args.max_runs < 0:
        parser.error("Batch size must be positive; limits must be nonnegative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    # === EDITED: Validate unzipped outputs directory instead of zip file ===
    if not args.outputs.is_dir():
        parser.error(f"Outputs directory not found: {args.outputs}")
    # === END EDITED ===
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Output folder is not empty: {args.out}. Use a fresh --out folder.")
    df = load_test(args.splits, args.limit_per_class)
    run_items = list(RUNS.items())
    if args.max_runs:
        run_items = run_items[:args.max_runs]

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    config = {
        "status": "in_progress",
        "dataset": "original held-out test split",
        "metadata_sha256": hashlib.sha256((args.splits / "metadata.csv").read_bytes()).hexdigest(),
        # === EDITED: Record outputs directory path instead of zip archive metadata ===
        "outputs_dir": str(args.outputs),
        # === END EDITED ===
        "git_commit": git_commit,
        "n_images": len(df),
        "class_counts": df.true_label.value_counts().to_dict(),
        "model_runs": [name for name, _ in run_items],
        "conditions": CONDITIONS,
        "degradation_location": "after 224x224 resize, before normalization",
        "resampling": "Pillow bilinear downsampling and upsampling",
        "classifier_rule": "argmax; real=0, ai_generated=1",
        "batch_size": args.batch_size,
        "device": args.device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
        "limit_per_class": args.limit_per_class,
        "max_runs": args.max_runs,
    }
    config_file = args.out / "experiment_config.json"
    config_file.write_text(json.dumps(config, indent=2))
    pred_file = args.out / "per_image_predictions.csv.gz"
    rows = []
    start_time = time.monotonic()
    print(f"Images: {len(df)} | Runs: {len(run_items)} | Conditions: {len(CONDITIONS)}", flush=True)

    # === EDITED: Read checkpoints and baselines directly from unzipped outputs/ directory ===
    files = index(args.outputs)
    for name, tags in run_items:
        saved_base = baseline(files, name)
        model = build_classifier(model_name=tags["model"], pretrained=False)
        state = torch.load(files[name, "best_model.pt"], map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        del state
        model.to(device).eval()
        clean = None
        for condition, kind, value in CONDITIONS:
            result = predict(df, args.splits, model, device, args.batch_size, kind, value)
            stats = summarize(result)
            if condition == "original":
                clean = stats
                if not args.limit_per_class:
                    delta = stats["accuracy"] - saved_base["accuracy"]
                    if abs(delta) > 1e-4:
                        print(f"WARNING: clean accuracy differs from archived baseline by {delta:.6f}; investigate.", flush=True)
            row = dict(run_name=name, **tags, condition=condition, degradation=kind,
                       severity=value, **stats,
                       false_positive_rate=stats["fp"] / stats["n_real"],
                       false_negative_rate=stats["fn"] / stats["n_ai"],
                       archived_baseline_accuracy=saved_base["accuracy"],
                       archived_baseline_ai_recall=saved_base["ai_recall"],
                       accuracy_change_pp=100 * (stats["accuracy"] - clean["accuracy"]),
                       ai_recall_change_pp=100 * (stats["ai_recall"] - clean["ai_recall"]),
                       roc_auc_change_pp=100 * (stats["roc_auc"] - clean["roc_auc"]))
            result.assign(run_name=name, **tags, condition=condition).to_csv(
                pred_file, mode="a", header=not pred_file.exists(), index=False, compression="gzip"
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out / "summary_metrics.csv", index=False)
            print(f"{name} | {condition} | accuracy={stats['accuracy']:.4f} | "
                  f"elapsed={(time.monotonic()-start_time)/60:.1f} min", flush=True)
        del model
    # === END EDITED ===

    data = pd.DataFrame(rows)
    plots(data, args.out)
    config["status"] = "complete"
    config["n_summary_rows"] = len(data)
    config["elapsed_seconds"] = round(time.monotonic() - start_time, 2)
    config_file.write_text(json.dumps(config, indent=2))
    print(f"Complete. Results saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()