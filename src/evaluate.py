import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    add_dataset_arguments,
    create_dataloaders_from_args,
)
from src.model import build_classifier
from src.train import get_device


class GradCAM:
    """Compute class-discriminative Grad-CAM heatmaps for a target conv layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(
            self._backward_hook
        )

    def _forward_hook(
        self,
        module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        module: nn.Module,
        grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Return a normalized [0, 1] 2D heatmap for a single input tensor (1, C, H, W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[:, target_class].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        _, _, h, w = input_tensor.shape
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def get_target_conv_layer(model: nn.Module, backbone: str) -> nn.Module:
    """Select the final convolutional block for Grad-CAM based on backbone name."""
    key = backbone.lower()
    if key.startswith("resnet"):
        return model.layer4[-1]
    if key.startswith("densenet"):
        return model.features.norm5

    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError(f"Could not find a Conv2d layer for backbone '{backbone}'.")
    return last_conv


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert normalized (C, H, W) tensor back to [0, 1] RGB image (H, W, C)."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)
    img = img * std_arr + mean_arr
    return np.clip(img, 0.0, 1.0)


def _render_gradcam_panel(
    gradcam: GradCAM,
    input_tensor: torch.Tensor,
    true_idx: int,
    pred_idx: int,
    pred_prob: float,
    class_names: List[str],
    device: torch.device,
    cmap: object,
    out_file: Path,
) -> None:
    """Render and save a single 3-panel Grad-CAM figure."""
    single_input = input_tensor.unsqueeze(0).to(device)
    heatmap = gradcam.generate(single_input, target_class=pred_idx)
    orig_img = denormalize_image(input_tensor)
    heatmap_rgb = cmap(heatmap)[..., :3]
    overlay = np.clip(0.6 * orig_img + 0.4 * heatmap_rgb, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    axes[0].imshow(orig_img)
    axes[0].set_title(f"True: {class_names[true_idx]}")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Pred: {class_names[pred_idx]} ({pred_prob:.2f})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close(fig)


def save_gradcam_grid(
    model: nn.Module,
    backbone: str,
    loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    output_dir: Path,
    num_samples: int = 8,
    num_errors: int = 4,
) -> None:
    """Save Grad-CAM panels for initial test samples and misclassified error cases."""
    if num_samples <= 0 and num_errors <= 0:
        return

    cam_dir = output_dir / "gradcam"
    cam_dir.mkdir(parents=True, exist_ok=True)

    target_layer = get_target_conv_layer(model, backbone)
    gradcam = GradCAM(model, target_layer)
    cmap = plt.get_cmap("jet")

    saved_samples = 0
    saved_errors = 0
    try:
        for inputs, targets in loader:
            if saved_samples >= max(num_samples, 0) and saved_errors >= max(num_errors, 0):
                break

            for idx in range(inputs.size(0)):
                single_input = inputs[idx : idx + 1].to(device)
                true_idx = int(targets[idx].item())

                with torch.no_grad():
                    logits = model(single_input)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                pred_idx = int(np.argmax(probs))
                pred_prob = float(probs[pred_idx])

                if saved_samples < num_samples:
                    out_file = cam_dir / f"sample_{saved_samples:02d}_{class_names[pred_idx]}.png"
                    _render_gradcam_panel(
                        gradcam=gradcam,
                        input_tensor=inputs[idx],
                        true_idx=true_idx,
                        pred_idx=pred_idx,
                        pred_prob=pred_prob,
                        class_names=class_names,
                        device=device,
                        cmap=cmap,
                        out_file=out_file,
                    )
                    saved_samples += 1

                if pred_idx != true_idx and saved_errors < num_errors:
                    out_file = (
                        cam_dir
                        / f"error_{saved_errors:02d}_true-{class_names[true_idx]}_pred-{class_names[pred_idx]}.png"
                    )
                    _render_gradcam_panel(
                        gradcam=gradcam,
                        input_tensor=inputs[idx],
                        true_idx=true_idx,
                        pred_idx=pred_idx,
                        pred_prob=pred_prob,
                        class_names=class_names,
                        device=device,
                        cmap=cmap,
                        out_file=out_file,
                    )
                    saved_errors += 1

                if saved_samples >= max(num_samples, 0) and saved_errors >= max(num_errors, 0):
                    break
    finally:
        gradcam.remove_hooks()


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect ground-truth labels, predicted classes, and class probabilities."""
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.numpy().tolist())

    if not all_targets:
        raise ValueError("Test DataLoader yielded zero samples.")

    return (
        np.array(all_targets),
        np.array(all_preds),
        np.vstack(all_probs),
    )


def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """Compute sensitivity (recall), F1, and ROC-AUC for binary or multi-class tasks."""
    num_classes = len(class_names)
    is_binary = num_classes == 2
    average_mode = "binary" if is_binary else "macro"

    sensitivity = recall_score(y_true, y_pred, average=average_mode, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average_mode, zero_division=0)

    try:
        if is_binary:
            roc_auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            roc_auc = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro"
            )
    except ValueError:
        roc_auc = float("nan")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true, y_pred, target_names=class_names, digits=4, zero_division=0
        )
    )

    return {
        "sensitivity": float(sensitivity),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> None:
    """Save a confusion matrix plot to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained medical image classifier.")
    add_dataset_arguments(parser)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--gradcam-samples", type=int, default=8)
    parser.add_argument("--gradcam-errors", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)

    class_names = checkpoint["class_names"]
    backbone = checkpoint["backbone"]
    if "--image-size" not in __import__("sys").argv and "image_size" in checkpoint:
        args.image_size = checkpoint["image_size"]

    _, _, test_loader, loader_classes = create_dataloaders_from_args(args)
    if loader_classes != class_names:
        raise ValueError(
            f"Class order mismatch between checkpoint {class_names} and dataset {loader_classes}."
        )

    model = build_classifier(
        num_classes=len(class_names),
        backbone=backbone,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true, y_pred, y_prob = collect_predictions(model, test_loader, device)
    metrics = compute_evaluation_metrics(y_true, y_pred, y_prob, class_names)

    output_dir = Path(args.output_dir)
    cm_path = output_dir / "confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, class_names, cm_path)
    save_gradcam_grid(
        model=model,
        backbone=backbone,
        loader=test_loader,
        class_names=class_names,
        device=device,
        output_dir=output_dir,
        num_samples=args.gradcam_samples,
        num_errors=args.gradcam_errors,
    )

    print(
        f"Test Summary -> Sensitivity: {metrics['sensitivity']:.4f} | "
        f"F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
    )
    print(f"Confusion matrix saved to {cm_path}")
    if args.gradcam_samples > 0 or args.gradcam_errors > 0:
        print(f"Grad-CAM panels saved to {output_dir / 'gradcam'}")


if __name__ == "__main__":
    main()
