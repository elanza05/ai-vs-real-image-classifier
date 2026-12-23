"""
==============================================================================
CS470 - AI vs. Real Image Classifier | Outputs Inventory Checker (scripts/check_outputs.py)
==============================================================================
Author: Walid ELMellouki
Edited: Evan Lanza

What this file does:
    Scans the repository's local `outputs/` directory for the 16 expected
    training runs (4 architectures x 2 stages x 2 loss settings, seed=42),
    verifies that each run contains `best_model.pt` and `test_metrics.json`,
    and exports a clean summary table to `outputs/ood_results/inventory.csv`.

Note on edits:
    Refactored from the original zip-based workflow (`outputs.zip` ->
    `~/Downloads/CS470_summary.zip`) to read directly from the unzipped
    `outputs/` directory and save `inventory.csv` inside `outputs/ood_results/`
    for GitHub reproducibility. All edited sections are marked below.
==============================================================================
"""

import csv
import json
import sys
from pathlib import Path

# Resolve repository paths and expected 16-run matrix
# === EDITED: Added repo-relative paths for unzipped outputs/ layout ===
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUTS_DIR = REPO_ROOT / "outputs"
DEFAULT_SUMMARY_DIR = DEFAULT_OUTPUTS_DIR / "ood_results"
# === END EDITED ===

MODELS = ["resnet18", "resnet50", "mobilenet_v2", "efficientnet_b0"]
RUNS = {
    f"{m}_{s}_{w}_seed42": dict(model=m, stage=s, class_weights=w)
    for m in MODELS
    for s in ("frozen10", "frozen10_ft5")
    for w in ("weighted", "unweighted")
}


# Scan an unzipped outputs directory and map (run_name, filename) -> file Path
# === EDITED: Replaced zipfile.ZipFile indexing with local directory traversal ===
def index(outputs_dir: Path) -> dict:
    """Indexes best_model.pt and test_metrics.json files inside an unzipped outputs directory."""
    files = {}
    outputs_dir = Path(outputs_dir)
    if not outputs_dir.exists():
        raise FileNotFoundError(f"Outputs directory not found: {outputs_dir}")

    for p in outputs_dir.rglob("*"):
        if not p.is_file() or "__MACOSX" in p.parts:
            continue
        if p.name not in ("best_model.pt", "test_metrics.json"):
            continue
        key = (p.parent.name, p.name)
        if key in files:
            raise ValueError(f"Duplicate entry for {key}. Keep one folder per run in outputs/.")
        files[key] = p
    return files
# === END EDITED ===


# Load numeric baseline test metrics from a run's test_metrics.json
# === EDITED: Read test_metrics.json directly from disk instead of zip archive ===
def baseline(files: dict, name: str) -> dict:
    """Reads numeric baseline metrics from test_metrics.json for the given run name."""
    info = files.get((name, "test_metrics.json"))
    if info and info.stat().st_size < 100000:
        with open(info, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {k: v for k, v in data.items() if type(v) in (int, float)}
    return {}
# === END EDITED ===


# Verify all 16 expected runs and write inventory.csv into outputs/ood_results/
# === EDITED: Removed zip creation in ~/Downloads; writes plain CSV to outputs/ood_results/ ===
def check(outputs_dir: Path = DEFAULT_OUTPUTS_DIR, out_dir: Path = DEFAULT_SUMMARY_DIR) -> None:
    """Checks the unzipped outputs directory and saves inventory.csv under outputs/ood_results/."""
    outputs_dir = Path(outputs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "inventory.csv"

    rows = []
    files = index(outputs_dir)
    for name in sorted(set(RUNS) | {k[0] for k in files}):
        ck = files.get((name, "best_model.pt"))
        try:
            scores = baseline(files, name)
        except (ValueError, AttributeError, json.JSONDecodeError):
            scores = {}
        rows.append(
            dict(
                run_name=name,
                expected=name in RUNS,
                checkpoint_bytes=ck.stat().st_size if ck else 0,
                **scores,
            )
        )

    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with open(dest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    expected = [r for r in rows if r["expected"]]
    print("Expected checkpoints found:", sum(r["checkpoint_bytes"] > 0 for r in expected), "/ 16")
    print("Baseline scores found:", sum("accuracy" in r and "ai_recall" in r for r in expected), "/ 16")
    print("Saved inventory summary to:", dest)
# === END EDITED ===


# CLI entry point: defaults to repo outputs/ when run with no arguments
# === EDITED: Made CLI argument optional so running with no args checks ./outputs ===
if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit('Usage: python -m scripts.check_outputs ["/path/to/outputs"]')
    target_dir = Path(sys.argv[1]) if len(sys.argv) == 2 else DEFAULT_OUTPUTS_DIR
    check(target_dir)
# === END EDITED ===