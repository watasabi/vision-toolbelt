"""ConvNeXt backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# ConvNeXt (Original - Facebook 2022)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("convnext_atto")
def build_convnext_atto(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Atto backbone (smallest)."""
    model = timm.create_model("convnext_atto", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_femto")
def build_convnext_femto(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Femto backbone."""
    model = timm.create_model("convnext_femto", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_pico")
def build_convnext_pico(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Pico backbone."""
    model = timm.create_model("convnext_pico", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_nano")
def build_convnext_nano(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Nano backbone."""
    model = timm.create_model("convnext_nano", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_tiny")
def build_convnext_tiny(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Tiny backbone."""
    model = timm.create_model("convnext_tiny", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_small")
def build_convnext_small(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Small backbone."""
    model = timm.create_model("convnext_small", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_base")
def build_convnext_base(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Base backbone."""
    model = timm.create_model("convnext_base", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_large")
def build_convnext_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt Large backbone."""
    model = timm.create_model("convnext_large", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnext_xlarge")
def build_convnext_xlarge(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXt XLarge backbone."""
    model = timm.create_model("convnext_xlarge", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# ConvNeXtV2 (Facebook 2023 - improved with FCMAE pretraining)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("convnextv2_atto")
def build_convnextv2_atto(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Atto backbone (smallest)."""
    model = timm.create_model("convnextv2_atto", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_femto")
def build_convnextv2_femto(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Femto backbone."""
    model = timm.create_model("convnextv2_femto", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_pico")
def build_convnextv2_pico(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Pico backbone."""
    model = timm.create_model("convnextv2_pico", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_nano")
def build_convnextv2_nano(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Nano backbone."""
    model = timm.create_model("convnextv2_nano", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_tiny")
def build_convnextv2_tiny(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Tiny backbone."""
    model = timm.create_model("convnextv2_tiny", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_small")
def build_convnextv2_small(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Small backbone."""
    model = timm.create_model("convnextv2_small", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_base")
def build_convnextv2_base(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Base backbone."""
    model = timm.create_model("convnextv2_base", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_large")
def build_convnextv2_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Large backbone."""
    model = timm.create_model("convnextv2_large", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("convnextv2_huge")
def build_convnextv2_huge(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build ConvNeXtV2 Huge backbone."""
    model = timm.create_model("convnextv2_huge", pretrained=pretrained, num_classes=0)
    return model, model.num_features
