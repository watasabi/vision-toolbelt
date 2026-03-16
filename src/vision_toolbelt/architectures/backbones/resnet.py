"""ResNet backbones."""

import timm
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from vision_toolbelt.architectures.registry import BACKBONES


class _TorchvisionResNetBackbone(nn.Module):
    """Torchvision ResNet backbone that returns final pooled features.

    Torchvision's `resnet18` returns logits by default. For backbone usage we drop the
    classifier layer and return the pooled features shaped (B, C).
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self._stem_to_layer4 = nn.Sequential(*list(backbone.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self._stem_to_layer4(x)
        return features.flatten(1)


# ─────────────────────────────────────────────────────────────
# Standard ResNet
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("resnet18")
def build_resnet18(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build a `timm` ResNet18 backbone.

    Args:
        pretrained: If True, loads pretrained weights.

    Returns:
        Tuple of (backbone, num_features).
    """

    model = timm.create_model("resnet18", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet18_basic")
def build_resnet18_basic(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build a minimal torchvision ResNet18 backbone (example).

    This exists as a simple, dependency-light example of a backbone factory that
    integrates with the registry.

    Args:
        pretrained: If True, loads torchvision pretrained weights.

    Returns:
        Tuple of (backbone, num_features).
    """

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    backbone = _TorchvisionResNetBackbone(model)
    return backbone, 512


@BACKBONES.register("resnet26")
def build_resnet26(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet26 backbone."""
    model = timm.create_model("resnet26", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet34")
def build_resnet34(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet34 backbone."""
    model = timm.create_model("resnet34", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet50")
def build_resnet50(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet50 backbone."""
    model = timm.create_model("resnet50", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet101")
def build_resnet101(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet101 backbone."""
    model = timm.create_model("resnet101", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet152")
def build_resnet152(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet152 backbone."""
    model = timm.create_model("resnet152", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ResNet-D variants (improved stem with 3x3 convs)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("resnet18d")
def build_resnet18d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet18-D backbone (improved stem)."""
    model = timm.create_model("resnet18d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet26d")
def build_resnet26d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet26-D backbone (improved stem)."""
    model = timm.create_model("resnet26d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet34d")
def build_resnet34d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet34-D backbone (improved stem)."""
    model = timm.create_model("resnet34d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet50d")
def build_resnet50d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet50-D backbone (improved stem)."""
    model = timm.create_model("resnet50d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet101d")
def build_resnet101d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet101-D backbone (improved stem)."""
    model = timm.create_model("resnet101d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet152d")
def build_resnet152d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet152-D backbone (improved stem)."""
    model = timm.create_model("resnet152d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnet200d")
def build_resnet200d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNet200-D backbone (improved stem)."""
    model = timm.create_model("resnet200d", pretrained=pretrained, num_classes=0)
    return model, model.num_features
