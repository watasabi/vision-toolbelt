"""Vision Transformer (ViT) backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# ViT patch16 (standard 224x224)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("vit_tiny_patch16_224")
def build_vit_tiny_patch16_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Tiny backbone (patch16, 224x224)."""
    model = timm.create_model("vit_tiny_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_small_patch16_224")
def build_vit_small_patch16_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Small backbone (patch16, 224x224)."""
    model = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_base_patch16_224")
def build_vit_base_patch16_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Base backbone (patch16, 224x224)."""
    model = timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_large_patch16_224")
def build_vit_large_patch16_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Large backbone (patch16, 224x224)."""
    model = timm.create_model("vit_large_patch16_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_huge_patch14_224")
def build_vit_huge_patch14_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Huge backbone (patch14, 224x224)."""
    model = timm.create_model("vit_huge_patch14_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ViT patch16 (384x384 - higher resolution)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("vit_base_patch16_384")
def build_vit_base_patch16_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Base backbone (patch16, 384x384)."""
    model = timm.create_model("vit_base_patch16_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_large_patch16_384")
def build_vit_large_patch16_384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Large backbone (patch16, 384x384)."""
    model = timm.create_model("vit_large_patch16_384", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ViT patch8 (finer patches - better for small objects)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("vit_small_patch8_224")
def build_vit_small_patch8_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Small backbone (patch8, 224x224)."""
    model = timm.create_model("vit_small_patch8_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_base_patch8_224")
def build_vit_base_patch8_224(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Base backbone (patch8, 224x224)."""
    model = timm.create_model("vit_base_patch8_224", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ViT DINOv2 (Meta - self-supervised, excellent features)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("vit_small_patch14_dinov2")
def build_vit_small_patch14_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Small DINOv2 backbone (patch14, excellent for embeddings)."""
    model = timm.create_model("vit_small_patch14_dinov2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_base_patch14_dinov2")
def build_vit_base_patch14_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Base DINOv2 backbone (patch14, excellent for embeddings)."""
    model = timm.create_model("vit_base_patch14_dinov2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_large_patch14_dinov2")
def build_vit_large_patch14_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Large DINOv2 backbone (patch14, excellent for embeddings)."""
    model = timm.create_model("vit_large_patch14_dinov2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("vit_giant_patch14_dinov2")
def build_vit_giant_patch14_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Giant DINOv2 backbone (patch14, largest DINOv2)."""
    model = timm.create_model("vit_giant_patch14_dinov2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ViT with registers (DINOv2 improved - better attention maps)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("vit_small_patch14_reg4_dinov2")
def build_vit_small_patch14_reg4_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Small DINOv2 with registers (improved attention)."""
    model = timm.create_model(
        "vit_small_patch14_reg4_dinov2", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("vit_base_patch14_reg4_dinov2")
def build_vit_base_patch14_reg4_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Base DINOv2 with registers (improved attention)."""
    model = timm.create_model(
        "vit_base_patch14_reg4_dinov2", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("vit_large_patch14_reg4_dinov2")
def build_vit_large_patch14_reg4_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Large DINOv2 with registers (improved attention)."""
    model = timm.create_model(
        "vit_large_patch14_reg4_dinov2", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features


@BACKBONES.register("vit_giant_patch14_reg4_dinov2")
def build_vit_giant_patch14_reg4_dinov2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ViT Giant DINOv2 with registers (improved attention)."""
    model = timm.create_model(
        "vit_giant_patch14_reg4_dinov2", pretrained=pretrained, num_classes=0
    )
    return model, model.num_features
