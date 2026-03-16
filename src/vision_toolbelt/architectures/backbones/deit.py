"""DeiT (Data-efficient Image Transformer) backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# DeiT3 (Facebook 2022 - improved training recipe)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("deit3_small_patch16_224")
def build_deit3_small(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Small backbone (patch16, 224x224)."""
    model = timm.create_model("deit3_small_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_small_patch16_384")
def build_deit3_small_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Small backbone (patch16, 384x384)."""
    model = timm.create_model("deit3_small_patch16_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_medium_patch16_224")
def build_deit3_medium(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Medium backbone (patch16, 224x224)."""
    model = timm.create_model("deit3_medium_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_base_patch16_224")
def build_deit3_base(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Base backbone (patch16, 224x224)."""
    model = timm.create_model("deit3_base_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_base_patch16_384")
def build_deit3_base_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Base backbone (patch16, 384x384)."""
    model = timm.create_model("deit3_base_patch16_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_large_patch16_224")
def build_deit3_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Large backbone (patch16, 224x224)."""
    model = timm.create_model("deit3_large_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_large_patch16_384")
def build_deit3_large_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Large backbone (patch16, 384x384)."""
    model = timm.create_model("deit3_large_patch16_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("deit3_huge_patch14_224")
def build_deit3_huge(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Huge backbone (patch14, 224x224)."""
    model = timm.create_model("deit3_huge_patch14_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# DeiT3 with ImageNet-22k pretraining (fine-tuned on ImageNet-1k)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("deit3_small_patch16_224_in21k")
def build_deit3_small_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Small backbone (ImageNet-22k pretrained)."""
    model = timm.create_model(
        "deit3_small_patch16_224.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("deit3_medium_patch16_224_in21k")
def build_deit3_medium_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Medium backbone (ImageNet-22k pretrained)."""
    model = timm.create_model(
        "deit3_medium_patch16_224.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("deit3_base_patch16_224_in21k")
def build_deit3_base_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Base backbone (ImageNet-22k pretrained)."""
    model = timm.create_model(
        "deit3_base_patch16_224.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("deit3_large_patch16_224_in21k")
def build_deit3_large_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Large backbone (ImageNet-22k pretrained)."""
    model = timm.create_model(
        "deit3_large_patch16_224.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("deit3_huge_patch14_224_in21k")
def build_deit3_huge_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build DeiT3 Huge backbone (ImageNet-22k pretrained)."""
    model = timm.create_model(
        "deit3_huge_patch14_224.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features

