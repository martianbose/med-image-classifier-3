import torch.nn as nn
from torchvision import models

SUPPORTED_BACKBONES = ("resnet18", "resnet50", "densenet121")


def build_classifier(
    num_classes: int,
    backbone: str = "resnet18",
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a transfer learning image classifier with a custom classification head."""
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    backbone_key = backbone.lower()
    if backbone_key not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose from {SUPPORTED_BACKBONES}."
        )

    if backbone_key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        head_params = set(model.fc.parameters())

    elif backbone_key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        head_params = set(model.fc.parameters())

    elif backbone_key == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        head_params = set(model.classifier.parameters())

    if freeze_backbone:
        for param in model.parameters():
            if param not in head_params:
                param.requires_grad = False

    return model
