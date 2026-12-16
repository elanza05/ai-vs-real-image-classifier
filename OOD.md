# Reproduce the FLUX evaluation

Use Python 3.11 in the repository root with the project requirements installed. The original evaluation used torch 2.15.0 and torchvision 0.29.2 on CPU. Keep models and data outside Git. Extract ood.zip into ../dataset/ so ../dataset/ood/metadata.csv exists. Use the original team outputs.zip containing the 16 seed-42 run folders.

    python -m scripts.evaluate_ood ~/Downloads/outputs.zip

If only extracted checkpoints are available, create the equivalent archive from the repository root on macOS or Linux.

    zip -r ../checkpoints.zip outputs -i '*/best_model.pt' '*/test_metrics.json'
    python -m scripts.evaluate_ood ../checkpoints.zip

Compare outputs/ood_results/ood_summary_metrics.csv with the submitted CSV by run_name and generator_name. Check counts exactly and floating-point metrics with a small tolerance across platforms. The unweighted and weighted figures show the corresponding fine-tuned runs. Training weights do not change the evaluation loss. AI is class 1. The combined and flux_schnell rows are identical because only one generator was evaluated.

The included ood_metadata.csv identifies the evaluated images. See source.txt in the shared data archive for provenance. For optional resampling only, scripts/prepare_ood.py needs huggingface_hub and pyarrow and writes to ~/Downloads/dataset/ood. It uses the live dataset revision and may select different images if the upstream dataset changes. Use the supplied image archive for exact reproduction.
