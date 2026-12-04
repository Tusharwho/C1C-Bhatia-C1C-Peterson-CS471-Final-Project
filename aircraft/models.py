"""The two CNNs we compare, plus checkpoint save/load."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

ARCHES = ("scratch_cnn", "resnet18")


class SmallCNN(nn.Module):
    """Model A: a 4-block CNN trained from scratch.

    Each block is (Conv-BN-ReLU) x2 -> MaxPool. Then global average pooling,
    dropout and one linear layer that outputs a score per aircraft class.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def make_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Model B: ResNet-18 with a new final layer for our classes.

    ``pretrained=True`` loads ImageNet weights (downloaded once, ~45 MB). Use
    ``pretrained=False`` when you're about to load our own checkpoint anyway.
    """
    from torchvision import models

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
    return m


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "scratch_cnn":
        return SmallCNN(num_classes)
    if arch == "resnet18":
        return make_resnet18(num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown arch {arch!r}; choose from {ARCHES}")


def count_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model: nn.Module, arch: str, classes, img_size: int, mean, std,
                    pad_color, box_padding: float, extra: dict | None = None, half: bool = True) -> Path:
    """Save everything needed to rebuild the model and preprocess an image exactly as in training.

    Weights are stored as float16 by default, which halves the file (~22 MB for ResNet-18)
    so it fits comfortably in the GitHub repo. They're converted back to float32 on load.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: (v.half() if half and v.is_floating_point() else v).cpu() for k, v in model.state_dict().items()}
    torch.save({
        "format_version": 1,
        "state_dict": sd,
        "arch": arch,
        "classes": list(classes),
        "img_size": int(img_size),
        "mean": list(mean), "std": list(std), "pad_color": list(pad_color),
        "box_padding": float(box_padding),
        "extra": extra or {},
    }, path)
    return path


def load_checkpoint(path, device="cpu"):
    """Return (model in eval mode, metadata dict)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(sd)
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
