"""EfficientViT backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# EfficientViT-B (MIT - efficient for mobile/edge)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("efficientvit_b0")
def build_efficientvit_b0(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B0 backbone (smallest, fastest)."""
    model = timm.create_model("efficientvit_b0", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b1")
def build_efficientvit_b1(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B1 backbone."""
    model = timm.create_model("efficientvit_b1", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b1_r256")
def build_efficientvit_b1_r256(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B1 backbone (256x256)."""
    model = timm.create_model("efficientvit_b1.r256_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b1_r288")
def build_efficientvit_b1_r288(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B1 backbone (288x288)."""
    model = timm.create_model("efficientvit_b1.r288_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b2")
def build_efficientvit_b2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B2 backbone."""
    model = timm.create_model("efficientvit_b2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b2_r256")
def build_efficientvit_b2_r256(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B2 backbone (256x256)."""
    model = timm.create_model("efficientvit_b2.r256_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b2_r288")
def build_efficientvit_b2_r288(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B2 backbone (288x288)."""
    model = timm.create_model("efficientvit_b2.r288_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b3")
def build_efficientvit_b3(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B3 backbone."""
    model = timm.create_model("efficientvit_b3", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b3_r256")
def build_efficientvit_b3_r256(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B3 backbone (256x256)."""
    model = timm.create_model("efficientvit_b3.r256_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_b3_r288")
def build_efficientvit_b3_r288(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-B3 backbone (288x288)."""
    model = timm.create_model("efficientvit_b3.r288_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# EfficientViT-L (MIT - larger variants)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("efficientvit_l1")
def build_efficientvit_l1(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L1 backbone."""
    model = timm.create_model("efficientvit_l1", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l2")
def build_efficientvit_l2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L2 backbone."""
    model = timm.create_model("efficientvit_l2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l2_r256")
def build_efficientvit_l2_r256(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L2 backbone (256x256)."""
    model = timm.create_model("efficientvit_l2.r256_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l2_r288")
def build_efficientvit_l2_r288(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L2 backbone (288x288)."""
    model = timm.create_model("efficientvit_l2.r288_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l2_r384")
def build_efficientvit_l2_r384(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L2 backbone (384x384)."""
    model = timm.create_model("efficientvit_l2.r384_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l3")
def build_efficientvit_l3(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L3 backbone."""
    model = timm.create_model("efficientvit_l3", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l3_r256")
def build_efficientvit_l3_r256(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L3 backbone (256x256)."""
    model = timm.create_model("efficientvit_l3.r256_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientvit_l3_r320")
def build_efficientvit_l3_r320(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientViT-L3 backbone (320x320)."""
    model = timm.create_model("efficientvit_l3.r320_in1k", pretrained=pretrained, num_classes=0)
    return model, model.num_features

