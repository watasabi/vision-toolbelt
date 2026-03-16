"""MobileNet backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# MobileNetV2
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("mobilenetv2_050")
def build_mobilenetv2_050(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV2 0.5x backbone."""
    model = timm.create_model("mobilenetv2_050", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv2_100")
def build_mobilenetv2_100(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV2 1.0x backbone."""
    model = timm.create_model("mobilenetv2_100", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv2_110d")
def build_mobilenetv2_110d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV2 1.1x backbone (depth multiplier)."""
    model = timm.create_model("mobilenetv2_110d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv2_120d")
def build_mobilenetv2_120d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV2 1.2x backbone (depth multiplier)."""
    model = timm.create_model("mobilenetv2_120d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv2_140")
def build_mobilenetv2_140(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV2 1.4x backbone."""
    model = timm.create_model("mobilenetv2_140", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# MobileNetV3
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("mobilenetv3_small_050")
def build_mobilenetv3_small_050(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV3 Small 0.5x backbone."""
    model = timm.create_model("mobilenetv3_small_050", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv3_small_075")
def build_mobilenetv3_small_075(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV3 Small 0.75x backbone."""
    model = timm.create_model("mobilenetv3_small_075", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv3_small_100")
def build_mobilenetv3_small_100(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV3 Small 1.0x backbone."""
    model = timm.create_model("mobilenetv3_small_100", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv3_large_100")
def build_mobilenetv3_large_100(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV3 Large 1.0x backbone."""
    model = timm.create_model("mobilenetv3_large_100", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv3_large_150d")
def build_mobilenetv3_large_150d(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV3 Large 1.5x backbone (depth multiplier)."""
    model = timm.create_model("mobilenetv3_large_150d", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# MobileNetV4 (Google 2024 - latest generation)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("mobilenetv4_conv_small")
def build_mobilenetv4_conv_small(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV4 Conv Small backbone."""
    model = timm.create_model("mobilenetv4_conv_small", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv4_conv_medium")
def build_mobilenetv4_conv_medium(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV4 Conv Medium backbone."""
    model = timm.create_model("mobilenetv4_conv_medium", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv4_conv_large")
def build_mobilenetv4_conv_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV4 Conv Large backbone."""
    model = timm.create_model("mobilenetv4_conv_large", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv4_conv_aa_large")
def build_mobilenetv4_conv_aa_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV4 Conv AA Large backbone (anti-aliasing)."""
    model = timm.create_model("mobilenetv4_conv_aa_large", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv4_hybrid_medium")
def build_mobilenetv4_hybrid_medium(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV4 Hybrid Medium backbone (Conv + Attention)."""
    model = timm.create_model("mobilenetv4_hybrid_medium", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("mobilenetv4_hybrid_large")
def build_mobilenetv4_hybrid_large(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build MobileNetV4 Hybrid Large backbone (Conv + Attention)."""
    model = timm.create_model("mobilenetv4_hybrid_large", pretrained=pretrained, num_classes=0)
    return model, model.num_features
