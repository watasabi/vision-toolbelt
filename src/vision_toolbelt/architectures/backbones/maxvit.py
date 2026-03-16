"""MaxViT (Multi-Axis Vision Transformer) backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# MaxViT (Google 2022 - Hybrid CNN + Transformer)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("maxvit_tiny_tf_224")
def build_maxvit_tiny_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Tiny backbone (224x224)."""
    model = timm.create_model("maxvit_tiny_tf_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_tiny_tf_384")
def build_maxvit_tiny_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Tiny backbone (384x384)."""
    model = timm.create_model("maxvit_tiny_tf_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_tiny_tf_512")
def build_maxvit_tiny_512(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Tiny backbone (512x512)."""
    model = timm.create_model("maxvit_tiny_tf_512", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_small_tf_224")
def build_maxvit_small_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Small backbone (224x224)."""
    model = timm.create_model("maxvit_small_tf_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_small_tf_384")
def build_maxvit_small_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Small backbone (384x384)."""
    model = timm.create_model("maxvit_small_tf_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_small_tf_512")
def build_maxvit_small_512(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Small backbone (512x512)."""
    model = timm.create_model("maxvit_small_tf_512", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_base_tf_224")
def build_maxvit_base_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Base backbone (224x224)."""
    model = timm.create_model("maxvit_base_tf_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_base_tf_384")
def build_maxvit_base_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Base backbone (384x384)."""
    model = timm.create_model("maxvit_base_tf_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_base_tf_512")
def build_maxvit_base_512(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Base backbone (512x512)."""
    model = timm.create_model("maxvit_base_tf_512", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_large_tf_224")
def build_maxvit_large_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Large backbone (224x224)."""
    model = timm.create_model("maxvit_large_tf_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_large_tf_384")
def build_maxvit_large_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Large backbone (384x384)."""
    model = timm.create_model("maxvit_large_tf_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("maxvit_large_tf_512")
def build_maxvit_large_512(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Large backbone (512x512)."""
    model = timm.create_model("maxvit_large_tf_512", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# MaxViT with ImageNet-21k pretraining
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("maxvit_base_tf_384_in21k")
def build_maxvit_base_384_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Base backbone (384x384, ImageNet-21k pretrained)."""
    model = timm.create_model(
        "maxvit_base_tf_384.in21k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("maxvit_base_tf_512_in21k")
def build_maxvit_base_512_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Base backbone (512x512, ImageNet-21k pretrained)."""
    model = timm.create_model(
        "maxvit_base_tf_512.in21k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("maxvit_large_tf_384_in21k")
def build_maxvit_large_384_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Large backbone (384x384, ImageNet-21k pretrained)."""
    model = timm.create_model(
        "maxvit_large_tf_384.in21k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("maxvit_large_tf_512_in21k")
def build_maxvit_large_512_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT Large backbone (512x512, ImageNet-21k pretrained)."""
    model = timm.create_model(
        "maxvit_large_tf_512.in21k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("maxvit_xlarge_tf_384_in21k")
def build_maxvit_xlarge_384_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT XLarge backbone (384x384, ImageNet-21k pretrained)."""
    model = timm.create_model(
        "maxvit_xlarge_tf_384.in21k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("maxvit_xlarge_tf_512_in21k")
def build_maxvit_xlarge_512_in21k(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MaxViT XLarge backbone (512x512, ImageNet-21k pretrained)."""
    model = timm.create_model(
        "maxvit_xlarge_tf_512.in21k_ft_in1k", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features

