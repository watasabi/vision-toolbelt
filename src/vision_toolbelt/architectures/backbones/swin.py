"""Swin Transformer backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# Swin Transformer V1 (224x224, window7)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("swin_tiny_patch4_window7_224")
def build_swin_tiny(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build Swin Tiny backbone (patch4, window7, 224x224)."""
    model = timm.create_model(
        "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swin_small_patch4_window7_224")
def build_swin_small(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build Swin Small backbone (patch4, window7, 224x224)."""
    model = timm.create_model(
        "swin_small_patch4_window7_224", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swin_base_patch4_window7_224")
def build_swin_base(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build Swin Base backbone (patch4, window7, 224x224)."""
    model = timm.create_model(
        "swin_base_patch4_window7_224", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swin_large_patch4_window7_224")
def build_swin_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build Swin Large backbone (patch4, window7, 224x224)."""
    model = timm.create_model(
        "swin_large_patch4_window7_224", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# Swin Transformer V1 (384x384, window12)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("swin_base_patch4_window12_384")
def build_swin_base_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build Swin Base backbone (patch4, window12, 384x384)."""
    model = timm.create_model(
        "swin_base_patch4_window12_384", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swin_large_patch4_window12_384")
def build_swin_large_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build Swin Large backbone (patch4, window12, 384x384)."""
    model = timm.create_model(
        "swin_large_patch4_window12_384", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# Swin Transformer V2 (Microsoft 2022 - improved training)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("swinv2_tiny_window8_256")
def build_swinv2_tiny(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Tiny backbone (window8, 256x256)."""
    model = timm.create_model(
        "swinv2_tiny_window8_256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_tiny_window16_256")
def build_swinv2_tiny_w16(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Tiny backbone (window16, 256x256)."""
    model = timm.create_model(
        "swinv2_tiny_window16_256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_small_window8_256")
def build_swinv2_small(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Small backbone (window8, 256x256)."""
    model = timm.create_model(
        "swinv2_small_window8_256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_small_window16_256")
def build_swinv2_small_w16(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Small backbone (window16, 256x256)."""
    model = timm.create_model(
        "swinv2_small_window16_256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_base_window8_256")
def build_swinv2_base(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Base backbone (window8, 256x256)."""
    model = timm.create_model(
        "swinv2_base_window8_256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_base_window16_256")
def build_swinv2_base_w16(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Base backbone (window16, 256x256)."""
    model = timm.create_model(
        "swinv2_base_window16_256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# SwinV2 with window size transfer (pretrained on 192, fine-tuned)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("swinv2_base_window12to16_192to256")
def build_swinv2_base_w12to16(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Base backbone (window12->16, 192->256, ImageNet-22k)."""
    model = timm.create_model(
        "swinv2_base_window12to16_192to256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_base_window12to24_192to384")
def build_swinv2_base_w12to24(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Base backbone (window12->24, 192->384, ImageNet-22k)."""
    model = timm.create_model(
        "swinv2_base_window12to24_192to384", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_large_window12to16_192to256")
def build_swinv2_large_w12to16(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Large backbone (window12->16, 192->256, ImageNet-22k)."""
    model = timm.create_model(
        "swinv2_large_window12to16_192to256", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("swinv2_large_window12to24_192to384")
def build_swinv2_large_w12to24(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build SwinV2 Large backbone (window12->24, 192->384, ImageNet-22k)."""
    model = timm.create_model(
        "swinv2_large_window12to24_192to384", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features
