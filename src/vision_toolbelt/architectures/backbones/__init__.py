"""Backbone implementations using timm."""

import timm
import torch.nn as nn

# Import all backbone builders to register them
# ResNet
from vision_toolbelt.architectures.backbones.resnet import (
    build_resnet18,
    build_resnet26,
    build_resnet34,
    build_resnet50,
    build_resnet101,
    build_resnet152,
    build_resnet18d,
    build_resnet26d,
    build_resnet34d,
    build_resnet50d,
    build_resnet101d,
    build_resnet152d,
    build_resnet200d,
)

# ResNeXt
from vision_toolbelt.architectures.backbones.resnext import (
    build_resnext50_32x4d,
    build_resnext50d_32x4d,
    build_resnext101_32x4d,
    build_resnext101_32x8d,
    build_resnext101_64x4d,
    build_resnext50_32x4d_ssl,
    build_resnext50_32x4d_swsl,
    build_resnext101_32x4d_swsl,
    build_resnext101_32x8d_swsl,
    build_resnext101_32x16d_swsl,
)

# DenseNet
from vision_toolbelt.architectures.backbones.densenet import (
    build_densenet121,
    build_densenet161,
    build_densenet169,
    build_densenet201,
    build_densenetblur121d,
)

# EfficientNet
from vision_toolbelt.architectures.backbones.efficientnet import (
    build_efficientnet_b0,
    build_efficientnet_b1,
    build_efficientnet_b2,
    build_efficientnet_b3,
    build_efficientnet_b4,
    build_efficientnet_b5,
    build_efficientnet_b6,
    build_efficientnet_b7,
    build_efficientnetv2_s,
    build_efficientnetv2_m,
    build_efficientnetv2_l,
    build_tf_efficientnetv2_b0,
    build_tf_efficientnetv2_b1,
    build_tf_efficientnetv2_b2,
    build_tf_efficientnetv2_b3,
    build_tf_efficientnetv2_s,
    build_tf_efficientnetv2_m,
    build_tf_efficientnetv2_l,
    build_tf_efficientnetv2_xl,
)

# MobileNet
from vision_toolbelt.architectures.backbones.mobilenet import (
    build_mobilenetv2_050,
    build_mobilenetv2_100,
    build_mobilenetv2_110d,
    build_mobilenetv2_120d,
    build_mobilenetv2_140,
    build_mobilenetv3_small_050,
    build_mobilenetv3_small_075,
    build_mobilenetv3_small_100,
    build_mobilenetv3_large_100,
    build_mobilenetv3_large_150d,
    build_mobilenetv4_conv_small,
    build_mobilenetv4_conv_medium,
    build_mobilenetv4_conv_large,
    build_mobilenetv4_conv_aa_large,
    build_mobilenetv4_hybrid_medium,
    build_mobilenetv4_hybrid_large,
)

# RegNet
from vision_toolbelt.architectures.backbones.regnet import (
    build_regnetx_002,
    build_regnetx_004,
    build_regnetx_006,
    build_regnetx_008,
    build_regnetx_016,
    build_regnetx_032,
    build_regnetx_040,
    build_regnetx_064,
    build_regnetx_080,
    build_regnetx_120,
    build_regnetx_160,
    build_regnetx_320,
    build_regnety_002,
    build_regnety_004,
    build_regnety_006,
    build_regnety_008,
    build_regnety_016,
    build_regnety_032,
    build_regnety_040,
    build_regnety_064,
    build_regnety_080,
    build_regnety_120,
    build_regnety_160,
    build_regnety_320,
)

# ConvNeXt
from vision_toolbelt.architectures.backbones.convnext import (
    build_convnext_atto,
    build_convnext_femto,
    build_convnext_pico,
    build_convnext_nano,
    build_convnext_tiny,
    build_convnext_small,
    build_convnext_base,
    build_convnext_large,
    build_convnext_xlarge,
    build_convnextv2_atto,
    build_convnextv2_femto,
    build_convnextv2_pico,
    build_convnextv2_nano,
    build_convnextv2_tiny,
    build_convnextv2_small,
    build_convnextv2_base,
    build_convnextv2_large,
    build_convnextv2_huge,
)

# ViT
from vision_toolbelt.architectures.backbones.vit import (
    build_vit_tiny_patch16_224,
    build_vit_small_patch16_224,
    build_vit_base_patch16_224,
    build_vit_large_patch16_224,
    build_vit_huge_patch14_224,
    build_vit_base_patch16_384,
    build_vit_large_patch16_384,
    build_vit_small_patch8_224,
    build_vit_base_patch8_224,
    build_vit_small_patch14_dinov2,
    build_vit_base_patch14_dinov2,
    build_vit_large_patch14_dinov2,
    build_vit_giant_patch14_dinov2,
    build_vit_small_patch14_reg4_dinov2,
    build_vit_base_patch14_reg4_dinov2,
    build_vit_large_patch14_reg4_dinov2,
    build_vit_giant_patch14_reg4_dinov2,
)

# DeiT
from vision_toolbelt.architectures.backbones.deit import (
    build_deit3_small,
    build_deit3_small_384,
    build_deit3_medium,
    build_deit3_base,
    build_deit3_base_384,
    build_deit3_large,
    build_deit3_large_384,
    build_deit3_huge,
    build_deit3_small_in21k,
    build_deit3_medium_in21k,
    build_deit3_base_in21k,
    build_deit3_large_in21k,
    build_deit3_huge_in21k,
)

# Swin
from vision_toolbelt.architectures.backbones.swin import (
    build_swin_tiny,
    build_swin_small,
    build_swin_base,
    build_swin_large,
    build_swin_base_384,
    build_swin_large_384,
    build_swinv2_tiny,
    build_swinv2_tiny_w16,
    build_swinv2_small,
    build_swinv2_small_w16,
    build_swinv2_base,
    build_swinv2_base_w16,
    build_swinv2_base_w12to16,
    build_swinv2_base_w12to24,
    build_swinv2_large_w12to16,
    build_swinv2_large_w12to24,
)

# MaxViT
from vision_toolbelt.architectures.backbones.maxvit import (
    build_maxvit_tiny_224,
    build_maxvit_tiny_384,
    build_maxvit_tiny_512,
    build_maxvit_small_224,
    build_maxvit_small_384,
    build_maxvit_small_512,
    build_maxvit_base_224,
    build_maxvit_base_384,
    build_maxvit_base_512,
    build_maxvit_large_224,
    build_maxvit_large_384,
    build_maxvit_large_512,
    build_maxvit_base_384_in21k,
    build_maxvit_base_512_in21k,
    build_maxvit_large_384_in21k,
    build_maxvit_large_512_in21k,
    build_maxvit_xlarge_384_in21k,
    build_maxvit_xlarge_512_in21k,
)

# EfficientViT
from vision_toolbelt.architectures.backbones.efficientvit import (
    build_efficientvit_b0,
    build_efficientvit_b1,
    build_efficientvit_b1_r256,
    build_efficientvit_b1_r288,
    build_efficientvit_b2,
    build_efficientvit_b2_r256,
    build_efficientvit_b2_r288,
    build_efficientvit_b3,
    build_efficientvit_b3_r256,
    build_efficientvit_b3_r288,
    build_efficientvit_l1,
    build_efficientvit_l2,
    build_efficientvit_l2_r256,
    build_efficientvit_l2_r288,
    build_efficientvit_l2_r384,
    build_efficientvit_l3,
    build_efficientvit_l3_r256,
    build_efficientvit_l3_r320,
)


# ─────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────


def build_timm_backbone(
    model_name: str,
    pretrained: bool = True,
    features_only: bool = False,
    **kwargs,
) -> tuple[nn.Module, int]:
    """Build any timm backbone.

    Args:
        model_name: Name of the timm model (e.g., 'convnext_base', 'vit_base_patch16_224')
        pretrained: Use pretrained weights
        features_only: If True, returns feature extractor (for detection/segmentation)
        **kwargs: Additional arguments passed to timm.create_model

    Returns:
        Tuple of (backbone, num_features)
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=0,  # Remove classifier head
        features_only=features_only,
        **kwargs,
    )

    # Get number of features
    if features_only:
        # For feature pyramid, return last stage features
        num_features = model.feature_info[-1]["num_chs"]
    else:
        num_features = model.num_features

    return model, num_features


def list_available_models(filter_str: str = "") -> list[str]:
    """List available timm models.

    Args:
        filter_str: Filter string (e.g., 'resnet', 'vit', 'convnext')

    Returns:
        List of model names
    """
    return timm.list_models(filter_str, pretrained=True)


__all__ = [
    # ResNet
    "build_resnet18",
    "build_resnet26",
    "build_resnet34",
    "build_resnet50",
    "build_resnet101",
    "build_resnet152",
    "build_resnet18d",
    "build_resnet26d",
    "build_resnet34d",
    "build_resnet50d",
    "build_resnet101d",
    "build_resnet152d",
    "build_resnet200d",
    # ResNeXt
    "build_resnext50_32x4d",
    "build_resnext50d_32x4d",
    "build_resnext101_32x4d",
    "build_resnext101_32x8d",
    "build_resnext101_64x4d",
    "build_resnext50_32x4d_ssl",
    "build_resnext50_32x4d_swsl",
    "build_resnext101_32x4d_swsl",
    "build_resnext101_32x8d_swsl",
    "build_resnext101_32x16d_swsl",
    # DenseNet
    "build_densenet121",
    "build_densenet161",
    "build_densenet169",
    "build_densenet201",
    "build_densenetblur121d",
    # EfficientNet
    "build_efficientnet_b0",
    "build_efficientnet_b1",
    "build_efficientnet_b2",
    "build_efficientnet_b3",
    "build_efficientnet_b4",
    "build_efficientnet_b5",
    "build_efficientnet_b6",
    "build_efficientnet_b7",
    "build_efficientnetv2_s",
    "build_efficientnetv2_m",
    "build_efficientnetv2_l",
    "build_tf_efficientnetv2_b0",
    "build_tf_efficientnetv2_b1",
    "build_tf_efficientnetv2_b2",
    "build_tf_efficientnetv2_b3",
    "build_tf_efficientnetv2_s",
    "build_tf_efficientnetv2_m",
    "build_tf_efficientnetv2_l",
    "build_tf_efficientnetv2_xl",
    # MobileNet
    "build_mobilenetv2_050",
    "build_mobilenetv2_100",
    "build_mobilenetv2_110d",
    "build_mobilenetv2_120d",
    "build_mobilenetv2_140",
    "build_mobilenetv3_small_050",
    "build_mobilenetv3_small_075",
    "build_mobilenetv3_small_100",
    "build_mobilenetv3_large_100",
    "build_mobilenetv3_large_150d",
    "build_mobilenetv4_conv_small",
    "build_mobilenetv4_conv_medium",
    "build_mobilenetv4_conv_large",
    "build_mobilenetv4_conv_aa_large",
    "build_mobilenetv4_hybrid_medium",
    "build_mobilenetv4_hybrid_large",
    # RegNet
    "build_regnetx_002",
    "build_regnetx_004",
    "build_regnetx_006",
    "build_regnetx_008",
    "build_regnetx_016",
    "build_regnetx_032",
    "build_regnetx_040",
    "build_regnetx_064",
    "build_regnetx_080",
    "build_regnetx_120",
    "build_regnetx_160",
    "build_regnetx_320",
    "build_regnety_002",
    "build_regnety_004",
    "build_regnety_006",
    "build_regnety_008",
    "build_regnety_016",
    "build_regnety_032",
    "build_regnety_040",
    "build_regnety_064",
    "build_regnety_080",
    "build_regnety_120",
    "build_regnety_160",
    "build_regnety_320",
    # ConvNeXt
    "build_convnext_atto",
    "build_convnext_femto",
    "build_convnext_pico",
    "build_convnext_nano",
    "build_convnext_tiny",
    "build_convnext_small",
    "build_convnext_base",
    "build_convnext_large",
    "build_convnext_xlarge",
    "build_convnextv2_atto",
    "build_convnextv2_femto",
    "build_convnextv2_pico",
    "build_convnextv2_nano",
    "build_convnextv2_tiny",
    "build_convnextv2_small",
    "build_convnextv2_base",
    "build_convnextv2_large",
    "build_convnextv2_huge",
    # ViT
    "build_vit_tiny_patch16_224",
    "build_vit_small_patch16_224",
    "build_vit_base_patch16_224",
    "build_vit_large_patch16_224",
    "build_vit_huge_patch14_224",
    "build_vit_base_patch16_384",
    "build_vit_large_patch16_384",
    "build_vit_small_patch8_224",
    "build_vit_base_patch8_224",
    "build_vit_small_patch14_dinov2",
    "build_vit_base_patch14_dinov2",
    "build_vit_large_patch14_dinov2",
    "build_vit_giant_patch14_dinov2",
    "build_vit_small_patch14_reg4_dinov2",
    "build_vit_base_patch14_reg4_dinov2",
    "build_vit_large_patch14_reg4_dinov2",
    "build_vit_giant_patch14_reg4_dinov2",
    # DeiT
    "build_deit3_small",
    "build_deit3_small_384",
    "build_deit3_medium",
    "build_deit3_base",
    "build_deit3_base_384",
    "build_deit3_large",
    "build_deit3_large_384",
    "build_deit3_huge",
    "build_deit3_small_in21k",
    "build_deit3_medium_in21k",
    "build_deit3_base_in21k",
    "build_deit3_large_in21k",
    "build_deit3_huge_in21k",
    # Swin
    "build_swin_tiny",
    "build_swin_small",
    "build_swin_base",
    "build_swin_large",
    "build_swin_base_384",
    "build_swin_large_384",
    "build_swinv2_tiny",
    "build_swinv2_tiny_w16",
    "build_swinv2_small",
    "build_swinv2_small_w16",
    "build_swinv2_base",
    "build_swinv2_base_w16",
    "build_swinv2_base_w12to16",
    "build_swinv2_base_w12to24",
    "build_swinv2_large_w12to16",
    "build_swinv2_large_w12to24",
    # MaxViT
    "build_maxvit_tiny_224",
    "build_maxvit_tiny_384",
    "build_maxvit_tiny_512",
    "build_maxvit_small_224",
    "build_maxvit_small_384",
    "build_maxvit_small_512",
    "build_maxvit_base_224",
    "build_maxvit_base_384",
    "build_maxvit_base_512",
    "build_maxvit_large_224",
    "build_maxvit_large_384",
    "build_maxvit_large_512",
    "build_maxvit_base_384_in21k",
    "build_maxvit_base_512_in21k",
    "build_maxvit_large_384_in21k",
    "build_maxvit_large_512_in21k",
    "build_maxvit_xlarge_384_in21k",
    "build_maxvit_xlarge_512_in21k",
    # EfficientViT
    "build_efficientvit_b0",
    "build_efficientvit_b1",
    "build_efficientvit_b1_r256",
    "build_efficientvit_b1_r288",
    "build_efficientvit_b2",
    "build_efficientvit_b2_r256",
    "build_efficientvit_b2_r288",
    "build_efficientvit_b3",
    "build_efficientvit_b3_r256",
    "build_efficientvit_b3_r288",
    "build_efficientvit_l1",
    "build_efficientvit_l2",
    "build_efficientvit_l2_r256",
    "build_efficientvit_l2_r288",
    "build_efficientvit_l2_r384",
    "build_efficientvit_l3",
    "build_efficientvit_l3_r256",
    "build_efficientvit_l3_r320",
    # Utilities
    "build_timm_backbone",
    "list_available_models",
]
