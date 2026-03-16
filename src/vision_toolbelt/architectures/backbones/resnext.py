"""ResNeXt backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# ResNeXt (Facebook - grouped convolutions)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("resnext50_32x4d")
def build_resnext50_32x4d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-50 32x4d backbone."""
    model = timm.create_model("resnext50_32x4d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnext50d_32x4d")
def build_resnext50d_32x4d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-50d 32x4d backbone (improved stem)."""
    model = timm.create_model("resnext50d_32x4d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnext101_32x4d")
def build_resnext101_32x4d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-101 32x4d backbone."""
    model = timm.create_model("resnext101_32x4d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnext101_32x8d")
def build_resnext101_32x8d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-101 32x8d backbone (wider)."""
    model = timm.create_model("resnext101_32x8d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("resnext101_64x4d")
def build_resnext101_64x4d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-101 64x4d backbone (more groups)."""
    model = timm.create_model("resnext101_64x4d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ResNeXt with SWSL/SSL (Facebook semi-supervised pretraining)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("resnext50_32x4d_ssl")
def build_resnext50_32x4d_ssl(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-50 32x4d with SSL pretraining (Facebook)."""
    model = timm.create_model(
        "resnext50_32x4d.fb_ssl_yfcc100m_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("resnext50_32x4d_swsl")
def build_resnext50_32x4d_swsl(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-50 32x4d with SWSL pretraining (Facebook, 1B images)."""
    model = timm.create_model(
        "resnext50_32x4d.fb_swsl_ig1b_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("resnext101_32x4d_swsl")
def build_resnext101_32x4d_swsl(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-101 32x4d with SWSL pretraining (Facebook, 1B images)."""
    model = timm.create_model(
        "resnext101_32x4d.fb_swsl_ig1b_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("resnext101_32x8d_swsl")
def build_resnext101_32x8d_swsl(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-101 32x8d with SWSL pretraining (Facebook, 1B images)."""
    model = timm.create_model(
        "resnext101_32x8d.fb_swsl_ig1b_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("resnext101_32x16d_swsl")
def build_resnext101_32x16d_swsl(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ResNeXt-101 32x16d with SWSL pretraining (Facebook, 1B images)."""
    model = timm.create_model(
        "resnext101_32x16d.fb_swsl_ig1b_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features

