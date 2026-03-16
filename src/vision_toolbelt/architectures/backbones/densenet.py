"""DenseNet backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


@BACKBONES.register("densenet121")
def build_densenet121(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DenseNet-121 backbone."""
    model = timm.create_model("densenet121", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("densenet161")
def build_densenet161(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DenseNet-161 backbone."""
    model = timm.create_model("densenet161", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("densenet169")
def build_densenet169(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DenseNet-169 backbone."""
    model = timm.create_model("densenet169", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("densenet201")
def build_densenet201(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DenseNet-201 backbone."""
    model = timm.create_model("densenet201", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("densenetblur121d")
def build_densenetblur121d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DenseNet-121 with blur pooling (improved anti-aliasing)."""
    model = timm.create_model("densenetblur121d", pretrained=pretrained, num_classes=0)
    return model, model.num_features

