"""
==============================================================================
CS470 - AI vs. Real Image Classifier | Model Builder (models/classifier.py)
==============================================================================
What this file does:
    Provides a single helper function, `build_classifier(...)`, that loads a
    pretrained ImageNet CNN from `torchvision.models`, optionally freezes its
    feature-extraction backbone, and swaps in a binary classification head
    for `real` (0) vs. `ai_generated` (1).

Why we use a shared builder:
    - Keeps all architectures (`resnet18`, `resnet50`, `mobilenet_v2`,
      `efficientnet_b0`) behind one consistent interface so every teammate can
      plug into the exact same training, evaluation, and plotting pipeline.
    - Supports both Stage 1 (frozen backbone feature extraction) and Stage 2
      (unfrozen fine-tuning) via the `freeze_backbone` flag.

Quick Usage Example:
    from models.classifier import build_classifier

    model = build_classifier(
        model_name="resnet18",
        num_classes=2,
        freeze_backbone=True,
        dropout=0.3,
    )
==============================================================================
"""

import torch.nn as nn
from torchvision import models


def build_classifier(
    model_name: str = "resnet18",
    num_classes: int = 2,
    freeze_backbone: bool = True,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Loads a pretrained torchvision model and replaces its head for binary classification."""
    name = model_name.lower()

    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    elif name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    elif name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    else:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: resnet18, resnet50, mobilenet_v2, efficientnet_b0."
        )

    return model


if __name__ == "__main__":
    # Quick sanity check to verify parameter counts and output shape
    import torch

    net = build_classifier("resnet18", freeze_backbone=True)
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    total = sum(p.numel() for p in net.parameters())
    dummy = torch.randn(4, 3, 224, 224)
    out = net(dummy)
    print(f"ResNet18 loaded | Trainable params: {trainable:,} / {total:,} | Output shape: {out.shape}")
