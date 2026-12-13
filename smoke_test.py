import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def create_synthetic_dataset(root_dir: Path, num_classes: int = 2, per_split: int = 6) -> None:
    """Create tiny synthetic RGB images across train, val, and test splits."""
    rng = np.random.default_rng(42)
    splits = ("train", "val", "test")

    for split in splits:
        for cls_idx in range(num_classes):
            class_dir = root_dir / split / f"class_{cls_idx}"
            class_dir.mkdir(parents=True, exist_ok=True)

            for sample_idx in range(per_split):
                base = rng.integers(30, 200, size=(64, 64, 3), dtype=np.uint8)
                if cls_idx == 1:
                    base = np.clip(base.astype(np.int16) + 25, 0, 255).astype(np.uint8)

                img = Image.fromarray(base, mode="RGB")
                img.save(class_dir / f"img_{sample_idx:02d}.png")


def create_synthetic_patient_csv(
    images_dir: Path, csv_path: Path, num_patients: int = 12, scans_per_patient: int = 2
) -> None:
    """Create synthetic images and a patient-grouped CSV manifest."""
    rng = np.random.default_rng(123)
    images_dir.mkdir(parents=True, exist_ok=True)
    classes = ("benign", "malignant")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "label", "image_path"])
        writer.writeheader()
        for p_idx in range(num_patients):
            patient_id = f"PT_{p_idx:03d}"
            label = classes[p_idx % len(classes)]
            for s_idx in range(scans_per_patient):
                rel_name = f"{patient_id}_scan_{s_idx}.png"
                arr = rng.integers(25, 210, size=(64, 64, 3), dtype=np.uint8)
                if label == "malignant":
                    arr = np.clip(arr.astype(np.int16) + 30, 0, 255).astype(np.uint8)
                Image.fromarray(arr, mode="RGB").save(images_dir / rel_name)
                writer.writerow(
                    {
                        "patient_id": patient_id,
                        "label": label,
                        "image_path": rel_name,
                    }
                )


def run_cmd(cmd: list[str], cwd: Path) -> None:
    """Run a CLI command and fail loudly with stdout/stderr if it exits non-zero."""
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.strip(), file=sys.stderr)
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    temp_root = Path(tempfile.mkdtemp(prefix="med_clf_smoke_"))

    try:
        data_dir = temp_root / "data"
        ckpt_dir = temp_root / "checkpoints"
        out_dir = temp_root / "outputs"

        create_synthetic_dataset(data_dir, num_classes=2, per_split=6)

        run_cmd(
            [
                sys.executable,
                "-m",
                "src.train",
                "--dataset-type",
                "folder",
                "--data-dir",
                str(data_dir),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--backbone",
                "resnet18",
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--image-size",
                "64",
                "--num-workers",
                "0",
                "--seed",
                "42",
                "--no-pretrained",
                "--class-weighted",
            ],
            cwd=repo_root,
        )

        ckpt_path = ckpt_dir / "best_model.pt"
        if not ckpt_path.exists():
            raise AssertionError(f"Expected checkpoint not found at {ckpt_path}")

        run_cmd(
            [
                sys.executable,
                "-m",
                "src.evaluate",
                "--dataset-type",
                "folder",
                "--data-dir",
                str(data_dir),
                "--checkpoint",
                str(ckpt_path),
                "--output-dir",
                str(out_dir),
                "--batch-size",
                "4",
                "--num-workers",
                "0",
                "--gradcam-samples",
                "2",
                "--gradcam-errors",
                "2",
            ],
            cwd=repo_root,
        )

        cm_path = out_dir / "confusion_matrix.png"
        cam_files = list((out_dir / "gradcam").glob("sample_*.png"))
        if not cm_path.exists():
            raise AssertionError(f"Expected confusion matrix not found at {cm_path}")
        if len(cam_files) < 2:
            raise AssertionError(f"Expected at least 2 Grad-CAM sample images, found {len(cam_files)}")

        # Also verify patient-grouped CSV loading and split CSV persistence
        csv_images_dir = temp_root / "csv_images"
        csv_file = temp_root / "patients.csv"
        splits_dir = temp_root / "splits"
        create_synthetic_patient_csv(csv_images_dir, csv_file)

        run_cmd(
            [
                sys.executable,
                "-m",
                "src.train",
                "--dataset-type",
                "csv",
                "--csv-path",
                str(csv_file),
                "--image-root",
                str(csv_images_dir),
                "--save-splits-dir",
                str(splits_dir),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--backbone",
                "resnet18",
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--image-size",
                "64",
                "--num-workers",
                "0",
                "--seed",
                "42",
                "--no-pretrained",
                "--class-weighted",
            ],
            cwd=repo_root,
        )

        for split_name in ("train", "val", "test"):
            split_csv = splits_dir / f"{split_name}_split.csv"
            if not split_csv.exists():
                raise AssertionError(f"Expected persisted split file at {split_csv}")

        print("\nSmoke test passed: folder + patient-grouped CSV pipelines worked end to end.")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
