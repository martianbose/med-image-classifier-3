import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.dataset import add_dataset_arguments, create_dataloaders_from_args
from src.model import SUPPORTED_BACKBONES, build_classifier


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select the best available training device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_targets(dataset: object) -> List[int]:
    """Extract integer class labels from a Dataset or Subset."""
    if isinstance(dataset, Subset):
        parent_targets = extract_targets(dataset.dataset)
        return [parent_targets[i] for i in dataset.indices]
    if hasattr(dataset, "targets"):
        return [int(y) for y in getattr(dataset, "targets")]
    return [int(y) for _, y in dataset]  # type: ignore[misc]


def compute_class_weights(
    targets: List[int],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute balanced inverse-frequency weights per class from training targets."""
    counts = np.bincount(np.asarray(targets), minlength=num_classes).astype(np.float32)
    if np.any(counts == 0):
        raise ValueError(
            f"Cannot compute class weights; one or more classes have 0 samples: {counts.tolist()}"
        )
    total = float(counts.sum())
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, Dict[str, float]]:
    """Run one training or evaluation epoch and return loss and summary metrics."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in tqdm(loader, leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    dataset_size = len(loader.dataset)
    avg_loss = running_loss / max(dataset_size, 1)
    average_mode = "binary" if len(set(all_targets)) == 2 else "macro"

    metrics = {
        "sensitivity": float(
            recall_score(all_targets, all_preds, average=average_mode, zero_division=0)
        ),
        "f1": float(
            f1_score(all_targets, all_preds, average=average_mode, zero_division=0)
        ),
    }
    return avg_loss, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train medical image classifier.")
    add_dataset_arguments(parser)
    parser.add_argument("--backbone", type=str, default="resnet18", choices=SUPPORTED_BACKBONES)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--class-weighted", action="store_true")
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, class_names = create_dataloaders_from_args(args)

    num_classes = len(class_names)
    weight_tensor: Optional[torch.Tensor] = None
    if args.class_weighted:
        train_targets = extract_targets(train_loader.dataset)
        weight_tensor = compute_class_weights(train_targets, num_classes, device)
        print(f"Using class weights: {weight_tensor.detach().cpu().tolist()}")

    model = build_classifier(
        num_classes=num_classes,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    scheduler = (
        None
        if args.no_scheduler
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )
    )

    best_val_f1 = -1.0
    best_ckpt_path = checkpoint_dir / "best_model.pt"

    print(
        f"Training on {device} | Seed: {args.seed} | Source: {args.dataset_type} | Classes: {class_names}"
    )
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Sens: {val_metrics['sensitivity']:.4f} | Val F1: {val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "image_size": args.image_size,
                    "dataset_type": args.dataset_type,
                    "class_weighted": args.class_weighted,
                    "seed": args.seed,
                    "val_f1": best_val_f1,
                },
                best_ckpt_path,
            )
            print(f"Saved new best checkpoint to {best_ckpt_path} (Val F1: {best_val_f1:.4f})")


if __name__ == "__main__":
    main()
