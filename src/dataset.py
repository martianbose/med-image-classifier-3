import argparse
import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# Standard ImageNet statistics; adjust if computing dataset-specific stats.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(
    image_size: int = 224,
    is_train: bool = True,
    allow_horizontal_flip: bool = False,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build image transforms without inverting anatomical laterality by default."""
    steps: List[Callable] = [transforms.Resize((image_size, image_size))]

    if is_train:
        if allow_horizontal_flip:
            steps.append(transforms.RandomHorizontalFlip(p=0.5))
        steps.append(transforms.RandomRotation(degrees=10))
        steps.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))

    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transforms.Compose(steps)


def group_split_by_patient(
    indices: List[int],
    patient_ids: List[str],
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, List[int]]:
    """Split sample indices into train, val, and test sets grouped by patient ID."""
    if not (len(indices) == len(patient_ids) and indices):
        raise ValueError("indices and patient_ids must be non-empty and equal length.")

    test_splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_val_pos, test_pos = next(test_splitter.split(indices, groups=patient_ids))

    train_val_indices = [indices[i] for i in train_val_pos]
    train_val_patients = [patient_ids[i] for i in train_val_pos]
    test_indices = [indices[i] for i in test_pos]

    relative_val = val_size / (1.0 - test_size)
    val_splitter = GroupShuffleSplit(
        n_splits=1, test_size=relative_val, random_state=random_state
    )
    train_pos, val_pos = next(
        val_splitter.split(train_val_indices, groups=train_val_patients)
    )

    return {
        "train": [train_val_indices[i] for i in train_pos],
        "val": [train_val_indices[i] for i in val_pos],
        "test": test_indices,
    }


def save_csv_splits(
    rows: List[Tuple[Path, str, str]],
    splits: Dict[str, List[int]],
    output_dir: Path,
    path_col: str = "image_path",
    label_col: str = "label",
    patient_col: str = "patient_id",
) -> None:
    """Persist train_split.csv, val_split.csv, and test_split.csv for reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_indices in splits.items():
        split_file = output_dir / f"{split_name}_split.csv"
        with split_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=[patient_col, label_col, path_col]
            )
            writer.writeheader()
            for idx in split_indices:
                resolved_path, label_str, patient_str = rows[idx]
                writer.writerow(
                    {
                        patient_col: patient_str,
                        label_col: label_str,
                        path_col: str(resolved_path),
                    }
                )


def _build_loaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    batch_size: int,
    num_workers: int,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Wrap train, val, and test datasets into DataLoaders."""
    if pin_memory is None:
        pin_memory = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def create_dataloaders(
    data_dir: str = "data",
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    allow_horizontal_flip: bool = False,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Create train, val, and test DataLoaders from ImageFolder directories."""
    root = Path(data_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    for split_path in (train_dir, val_dir, test_dir):
        if not split_path.exists():
            raise FileNotFoundError(f"Expected split directory not found: {split_path}")

    train_tf = get_transforms(
        image_size=image_size,
        is_train=True,
        allow_horizontal_flip=allow_horizontal_flip,
    )
    eval_tf = get_transforms(
        image_size=image_size,
        is_train=False,
        allow_horizontal_flip=False,
    )

    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(val_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    train_loader, val_loader, test_loader = _build_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, train_ds.classes


class _MedMNISTWrapper(Dataset):
    """Wrap a MedMNIST dataset to emit RGB PIL images and 1D integer labels."""

    def __init__(
        self,
        base_dataset: Dataset,
        transform: Optional[Callable] = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.transform = transform
        raw_labels = getattr(base_dataset, "labels", None)
        if raw_labels is not None:
            self.targets: List[int] = [int(np.asarray(y).squeeze()) for y in raw_labels]
        else:
            self.targets = [int(np.asarray(y).squeeze()) for _, y in base_dataset]

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[object, int]:
        img, target = self.base_dataset[idx]
        if isinstance(img, Image.Image):
            pil_img = img.convert("RGB")
        else:
            arr = np.asarray(img)
            if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.ndim == 2:
                pil_img = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
            else:
                pil_img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")

        if self.transform is not None:
            pil_img = self.transform(pil_img)

        label = int(np.asarray(target).squeeze())
        return pil_img, label


def create_medmnist_dataloaders(
    flag: str = "pathmnist",
    root: str = "data/medmnist",
    size: Optional[int] = 224,
    download: bool = True,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    allow_horizontal_flip: bool = False,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Create train, val, and test DataLoaders for a 2D MedMNIST dataset."""
    try:
        import medmnist
        from medmnist import INFO
        from medmnist import dataset as medmnist_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'medmnist' package is required for create_medmnist_dataloaders. "
            "Install it with: pip install medmnist"
        ) from exc

    flag_key = flag.lower()
    if flag_key not in INFO:
        raise ValueError(
            f"Unknown MedMNIST flag '{flag}'. Available flags: {sorted(INFO.keys())}"
        )

    info = INFO[flag_key]
    if info.get("task") == "multi-label, binary-class":
        raise ValueError(
            f"Dataset '{flag}' is multi-label; this classifier expects single-label classes."
        )

    python_class_name = info["python_class"]
    if not hasattr(medmnist_dataset, python_class_name):
        raise AttributeError(
            f"MedMNIST class '{python_class_name}' not found in medmnist.dataset (medmnist v{medmnist.__version__})."
        )
    data_class = getattr(medmnist_dataset, python_class_name)

    train_tf = get_transforms(
        image_size=image_size,
        is_train=True,
        allow_horizontal_flip=allow_horizontal_flip,
    )
    eval_tf = get_transforms(
        image_size=image_size,
        is_train=False,
        allow_horizontal_flip=False,
    )

    def _make_split(split: str, tf: Callable) -> _MedMNISTWrapper:
        kwargs = {"split": split, "download": download, "root": root}
        if size is not None:
            kwargs["size"] = size
        try:
            raw_ds = data_class(**kwargs)
        except TypeError:
            kwargs.pop("size", None)
            raw_ds = data_class(**kwargs)
        return _MedMNISTWrapper(raw_ds, transform=tf)

    train_ds = _make_split("train", train_tf)
    val_ds = _make_split("val", eval_tf)
    test_ds = _make_split("test", eval_tf)

    label_map: Dict[str, str] = info["label"]
    class_names = [label_map[str(i)] for i in range(len(label_map))]

    train_loader, val_loader, test_loader = _build_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, class_names


class _PatientCSVDataset(Dataset):
    """Load images and integer labels from rows of a patient-annotated CSV."""

    def __init__(
        self,
        records: List[Tuple[Path, int]],
        transform: Optional[Callable] = None,
    ) -> None:
        self.records = records
        self.transform = transform
        self.targets: List[int] = [label for _, label in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[object, int]:
        img_path, label = self.records[idx]
        with Image.open(img_path) as img:
            pil_img = img.convert("RGB")
        if self.transform is not None:
            pil_img = self.transform(pil_img)
        return pil_img, label


def create_csv_dataloaders(
    csv_path: str,
    image_root: str = ".",
    path_col: str = "image_path",
    label_col: str = "label",
    patient_col: str = "patient_id",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    save_splits_dir: Optional[str] = None,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    allow_horizontal_flip: bool = False,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Create patient-grouped train, val, and test DataLoaders from a CSV table."""
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    root_path = Path(image_root)
    rows: List[Tuple[Path, str, str]] = []
    with csv_file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for required_col in (path_col, label_col, patient_col):
            if reader.fieldnames is None or required_col not in reader.fieldnames:
                raise ValueError(
                    f"Missing required column '{required_col}' in {csv_file}. "
                    f"Found columns: {reader.fieldnames}"
                )
        for row in reader:
            raw_path = Path(row[path_col].strip())
            resolved_path = raw_path if raw_path.is_absolute() else root_path / raw_path
            label_str = row[label_col].strip()
            patient_str = row[patient_col].strip()
            if not label_str or not patient_str:
                continue
            rows.append((resolved_path, label_str, patient_str))

    if not rows:
        raise ValueError(f"No valid rows found in {csv_file}")

    class_names = sorted({label_str for _, label_str, _ in rows})
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}

    all_indices = list(range(len(rows)))
    patient_ids = [patient_str for _, _, patient_str in rows]
    splits = group_split_by_patient(
        indices=all_indices,
        patient_ids=patient_ids,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state,
    )

    if save_splits_dir:
        save_csv_splits(
            rows=rows,
            splits=splits,
            output_dir=Path(save_splits_dir),
            path_col=path_col,
            label_col=label_col,
            patient_col=patient_col,
        )

    train_tf = get_transforms(
        image_size=image_size,
        is_train=True,
        allow_horizontal_flip=allow_horizontal_flip,
    )
    eval_tf = get_transforms(
        image_size=image_size,
        is_train=False,
        allow_horizontal_flip=False,
    )

    def _subset_for_split(split_name: str, tf: Callable) -> Dataset:
        split_records = [
            (rows[i][0], label_to_idx[rows[i][1]]) for i in splits[split_name]
        ]
        return _PatientCSVDataset(split_records, transform=tf)

    train_ds = _subset_for_split("train", train_tf)
    val_ds = _subset_for_split("val", eval_tf)
    test_ds = _subset_for_split("test", eval_tf)

    train_loader, val_loader, test_loader = _build_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, class_names


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags for ImageFolder, MedMNIST, and patient-grouped CSV sources."""
    parser.add_argument(
        "--dataset-type",
        type=str,
        default="folder",
        choices=("folder", "medmnist", "csv"),
        help="Source format: folder (ImageFolder), medmnist, or csv (patient-grouped).",
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--allow-horizontal-flip", action="store_true")

    # MedMNIST options
    parser.add_argument("--medmnist-flag", type=str, default="pathmnist")
    parser.add_argument("--medmnist-root", type=str, default="data/medmnist")
    parser.add_argument("--medmnist-size", type=int, default=224)
    parser.add_argument("--no-download", action="store_true")

    # CSV options
    parser.add_argument("--csv-path", type=str, default="")
    parser.add_argument("--image-root", type=str, default=".")
    parser.add_argument("--path-col", type=str, default="image_path")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--patient-col", type=str, default="patient_id")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--save-splits-dir", type=str, default="")


def create_dataloaders_from_args(
    args: argparse.Namespace,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Build train, val, and test DataLoaders from parsed dataset CLI arguments."""
    dataset_type = args.dataset_type.lower()

    if dataset_type == "folder":
        return create_dataloaders(
            data_dir=args.data_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            allow_horizontal_flip=args.allow_horizontal_flip,
        )

    if dataset_type == "medmnist":
        return create_medmnist_dataloaders(
            flag=args.medmnist_flag,
            root=args.medmnist_root,
            size=args.medmnist_size,
            download=not args.no_download,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            allow_horizontal_flip=args.allow_horizontal_flip,
        )

    if dataset_type == "csv":
        if not args.csv_path:
            raise ValueError("--csv-path is required when --dataset-type csv is selected.")
        save_dir = args.save_splits_dir.strip() or None
        return create_csv_dataloaders(
            csv_path=args.csv_path,
            image_root=args.image_root,
            path_col=args.path_col,
            label_col=args.label_col,
            patient_col=args.patient_col,
            val_size=args.val_size,
            test_size=args.test_size,
            random_state=args.split_seed,
            save_splits_dir=save_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            allow_horizontal_flip=args.allow_horizontal_flip,
        )

    raise ValueError(f"Unsupported dataset type: {args.dataset_type}")
