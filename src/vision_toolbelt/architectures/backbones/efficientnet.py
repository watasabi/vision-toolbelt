"""EfficientNet backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# EfficientNet (Original)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("efficientnet_b0")
def build_efficientnet_b0(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B0 backbone."""
    model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b1")
def build_efficientnet_b1(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B1 backbone."""
    model = timm.create_model("efficientnet_b1", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b2")
def build_efficientnet_b2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B2 backbone."""
    model = timm.create_model("efficientnet_b2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b3")
def build_efficientnet_b3(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B3 backbone."""
    model = timm.create_model("efficientnet_b3", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b4")
def build_efficientnet_b4(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B4 backbone."""
    model = timm.create_model("efficientnet_b4", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b5")
def build_efficientnet_b5(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B5 backbone."""
    model = timm.create_model("efficientnet_b5", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b6")
def build_efficientnet_b6(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B6 backbone."""
    model = timm.create_model("efficientnet_b6", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnet_b7")
def build_efficientnet_b7(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNet-B7 backbone."""
    model = timm.create_model("efficientnet_b7", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# EfficientNetV2 (timm native)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("efficientnetv2_s")
def build_efficientnetv2_s(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNetV2-S backbone."""
    model = timm.create_model("efficientnetv2_s", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnetv2_m")
def build_efficientnetv2_m(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNetV2-M backbone."""
    model = timm.create_model("efficientnetv2_m", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("efficientnetv2_l")
def build_efficientnetv2_l(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build EfficientNetV2-L backbone."""
    model = timm.create_model("efficientnetv2_l", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# EfficientNetV2 (TensorFlow ports - official Google weights)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("tf_efficientnetv2_b0")
def build_tf_efficientnetv2_b0(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-B0 backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_b0", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_b1")
def build_tf_efficientnetv2_b1(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-B1 backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_b1", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_b2")
def build_tf_efficientnetv2_b2(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-B2 backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_b2", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_b3")
def build_tf_efficientnetv2_b3(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-B3 backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_b3", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_s")
def build_tf_efficientnetv2_s(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-S backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_s", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_m")
def build_tf_efficientnetv2_m(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-M backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_m", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_l")
def build_tf_efficientnetv2_l(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-L backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_l", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("tf_efficientnetv2_xl")
def build_tf_efficientnetv2_xl(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build TF EfficientNetV2-XL backbone (Google official weights)."""
    model = timm.create_model("tf_efficientnetv2_xl", pretrained=pretrained, num_classes=0)
    return model, model.num_features
