"""RegNet backbones from timm."""

import timm
import torch.nn as nn

from vision_toolbelt.architectures.registry import BACKBONES


# ─────────────────────────────────────────────────────────────
# RegNetX (Meta/Facebook - optimized for FLOPs)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("regnetx_002")
def build_regnetx_002(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-200MF backbone (~200M FLOPs)."""
    model = timm.create_model("regnetx_002", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_004")
def build_regnetx_004(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-400MF backbone (~400M FLOPs)."""
    model = timm.create_model("regnetx_004", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_006")
def build_regnetx_006(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-600MF backbone (~600M FLOPs)."""
    model = timm.create_model("regnetx_006", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_008")
def build_regnetx_008(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-800MF backbone (~800M FLOPs)."""
    model = timm.create_model("regnetx_008", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_016")
def build_regnetx_016(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-1.6GF backbone (~1.6G FLOPs)."""
    model = timm.create_model("regnetx_016", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_032")
def build_regnetx_032(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-3.2GF backbone (~3.2G FLOPs)."""
    model = timm.create_model("regnetx_032", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_040")
def build_regnetx_040(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-4.0GF backbone (~4.0G FLOPs)."""
    model = timm.create_model("regnetx_040", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_064")
def build_regnetx_064(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-6.4GF backbone (~6.4G FLOPs)."""
    model = timm.create_model("regnetx_064", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_080")
def build_regnetx_080(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-8.0GF backbone (~8.0G FLOPs)."""
    model = timm.create_model("regnetx_080", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_120")
def build_regnetx_120(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-12GF backbone (~12G FLOPs)."""
    model = timm.create_model("regnetx_120", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_160")
def build_regnetx_160(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-16GF backbone (~16G FLOPs)."""
    model = timm.create_model("regnetx_160", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnetx_320")
def build_regnetx_320(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetX-32GF backbone (~32G FLOPs)."""
    model = timm.create_model("regnetx_320", pretrained=pretrained, num_classes=0)
    return model, model.num_features


# ─────────────────────────────────────────────────────────────
# RegNetY (with Squeeze-and-Excitation)
# ─────────────────────────────────────────────────────────────


@BACKBONES.register("regnety_002")
def build_regnety_002(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-200MF backbone (~200M FLOPs, with SE)."""
    model = timm.create_model("regnety_002", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_004")
def build_regnety_004(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-400MF backbone (~400M FLOPs, with SE)."""
    model = timm.create_model("regnety_004", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_006")
def build_regnety_006(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-600MF backbone (~600M FLOPs, with SE)."""
    model = timm.create_model("regnety_006", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_008")
def build_regnety_008(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-800MF backbone (~800M FLOPs, with SE)."""
    model = timm.create_model("regnety_008", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_016")
def build_regnety_016(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-1.6GF backbone (~1.6G FLOPs, with SE)."""
    model = timm.create_model("regnety_016", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_032")
def build_regnety_032(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-3.2GF backbone (~3.2G FLOPs, with SE)."""
    model = timm.create_model("regnety_032", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_040")
def build_regnety_040(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-4.0GF backbone (~4.0G FLOPs, with SE)."""
    model = timm.create_model("regnety_040", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_064")
def build_regnety_064(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-6.4GF backbone (~6.4G FLOPs, with SE)."""
    model = timm.create_model("regnety_064", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_080")
def build_regnety_080(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-8.0GF backbone (~8.0G FLOPs, with SE)."""
    model = timm.create_model("regnety_080", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_120")
def build_regnety_120(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-12GF backbone (~12G FLOPs, with SE)."""
    model = timm.create_model("regnety_120", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_160")
def build_regnety_160(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-16GF backbone (~16G FLOPs, with SE)."""
    model = timm.create_model("regnety_160", pretrained=pretrained, num_classes=0)
    return model, model.num_features


@BACKBONES.register("regnety_320")
def build_regnety_320(pretrained: bool = True) -> tuple[nn.Module, int]:
    """Build RegNetY-32GF backbone (~32G FLOPs, with SE)."""
    model = timm.create_model("regnety_320", pretrained=pretrained, num_classes=0)
    return model, model.num_features

