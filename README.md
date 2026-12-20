# Medical Image Classifier (Multi-Modality / Organ-Aware Starter)

## Overview

**med-image-classifier-3** is a medical imaging software project focused on preparing, classifying, and evaluating medical images in a structured, repeatable workflow.

### Purpose
- **Standardize image classification:** Organize training, validation, and inference steps so experiments and predictions remain comparable across runs.
- **Support technical review:** Pair model outputs with clear preprocessing assumptions, metrics, and error checks rather than treating predictions as standalone answers.
- **Preserve reproducibility:** Keep dataset loaders, model definitions, training scripts, and reporting artifacts modular and documented.

### Contents & Core Components
- **Dataset & preprocessing pipeline:** Handles `[DICOM / NIfTI / PNG or JPEG exports]`, label mappings, train/validation/test splits, intensity normalization, and augmentations.
- **Model architectures:** Implements `[CNN baselines / transfer-learning backbones / vision models]` for binary or multi-class image categorization.
- **Training & evaluation scripts:** Runs optimization loops, checkpointing, confusion matrices, ROC/PR curves, and calibration or subgroup checks.
- **Inference & interface:** Exposes batch or single-image predictions via `[CLI scripts / notebooks / API / web app]`.
- **Configuration & tests:** Holds hyperparameters, environment specs, sample fixtures, and validation checks alongside the source files.

### Intended Users
- Machine learning engineers and researchers benchmarking medical imaging pipelines
- Students and reviewers inspecting training structure, evaluation methodology, and documentation
- Clinical or informatics collaborators validating data handling boundaries before any pilot study

### Current Status & Limitations
- Repository maturity, supported imaging modalities, and validation scope are `[Prototype / Academic Project / Benchmark]`.
- **Not for clinical use:** This repository is not a certified medical device and must not be used for diagnosis, triage, or treatment decisions; verify PHI/HIPAA de-identification, licensing of external weights, and test coverage in the repository before reuse.

PyTorch pipeline for classifying medical images across folder, MedMNIST, and patient-grouped CSV sources, with transfer learning backbones, imbalance handling, clinical-aware metrics, error-focused Grad-CAM interpretability, and reproducible patient splits.

> **Disclaimer:** This project is for educational and research purposes only. It is not a medical device and must not be used for clinical diagnosis, screening, or patient care decisions.

## Dataset & Privacy
* **Supported Sources (`--dataset-type`):**
  * `folder` — `ImageFolder` layout under `<data-dir>/train`, `<data-dir>/val`, and `<data-dir>/test`.
  * `medmnist` — 2D MedMNIST datasets via `--medmnist-flag` (for example, `pathmnist` or `pneumoniamnist`).
  * `csv` — Patient-grouped split from a manifest CSV (`--csv-path`) using `--patient-col` so scans from the same patient do not leak across train, validation, and test sets. When `--save-splits-dir` is set, `train_split.csv`, `val_split.csv`, and `test_split.csv` are exported for exact cohort reproducibility.
* **Data Handling:** Raw scans, patient identifiers/PHI, downloaded dataset archives, and model checkpoints are excluded via `.gitignore` and never committed to Git. Anatomical laterality flips (`--allow-horizontal-flip`) default to off to avoid inverting left/right structure.

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── smoke-test.yml
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
├── smoke_test.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
# If using --dataset-type medmnist:
pip install medmnist
```

## Training & Evaluation

### 1. ImageFolder Dataset
```bash
python -m src.train --dataset-type folder --data-dir data --backbone resnet18 --epochs 15 --class-weighted --seed 42
python -m src.evaluate --dataset-type folder --data-dir data --checkpoint checkpoints/best_model.pt --output-dir outputs
```

### 2. MedMNIST Dataset
```bash
python -m src.train --dataset-type medmnist --medmnist-flag pneumoniamnist --class-weighted --epochs 15 --seed 42
python -m src.evaluate --dataset-type medmnist --medmnist-flag pneumoniamnist --checkpoint checkpoints/best_model.pt --output-dir outputs
```

### 3. Patient-Grouped CSV Dataset
```bash
python -m src.train \
  --dataset-type csv \
  --csv-path data/metadata.csv \
  --image-root data \
  --path-col image_path \
  --label-col label \
  --patient-col patient_id \
  --save-splits-dir outputs/splits \
  --class-weighted \
  --seed 42
python -m src.evaluate \
  --dataset-type csv \
  --csv-path data/metadata.csv \
  --image-root data \
  --path-col image_path \
  --label-col label \
  --patient-col patient_id \
  --checkpoint checkpoints/best_model.pt \
  --output-dir outputs
```

### Key Training & Evaluation Flags
* `--seed <N>`: Sets deterministic seeds across Python, NumPy, and PyTorch.
* `--class-weighted`: Computes inverse-frequency class weights from training labels and passes them to `CrossEntropyLoss`.
* `--no-scheduler`: Disables the default `CosineAnnealingLR` learning-rate schedule (`--lr` to `--min-lr` over `--epochs`).
* `--save-splits-dir <DIR>`: Writes `train_split.csv`, `val_split.csv`, and `test_split.csv` for patient-grouped CSV datasets.
* `--gradcam-samples <N>` & `--gradcam-errors <M>`: Saves `<N>` standard Grad-CAM panels plus up to `<M>` misclassified (`y_pred != y_true`) Grad-CAM panels under `<output-dir>/gradcam/`.

## Outputs & Metrics
Running `python -m src.evaluate` prints a per-class classification report and summary metrics—**sensitivity (recall)**, **F1-score**, and **ROC-AUC**—and writes:
* `<output-dir>/confusion_matrix.png` — Test set confusion matrix.
* `<output-dir>/gradcam/sample_<idx>_<pred_class>.png` and `error_<idx>_true-<true>_pred-<pred>.png` — Grad-CAM region overlays for inspecting model focus and error modes.

## Testing & CI
Run the synthetic end-to-end smoke test locally (covers both `folder` and patient-grouped `csv` pipelines):

```bash
python smoke_test.py
```

The GitHub Actions workflow in `.github/workflows/smoke-test.yml` runs `python smoke_test.py` automatically on pushes and pull requests.

## License

Released under the [MIT License](LICENSE). This license applies to the source code and documentation only—not to third-party medical datasets, patient/PHI records, or external pretrained weights.
