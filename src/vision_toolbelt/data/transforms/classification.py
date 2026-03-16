"""Transforms for classification tasks."""

from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
from omegaconf import DictConfig


def get_train_transforms(
    image_size: int = 224,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
    augmentation_cfg: DictConfig | dict[str, Any] | None = None,
) -> A.Compose:
    """Get training transforms with augmentation.

    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        augmentation_cfg: Optional augmentation config from Hydra

    Returns:
        Albumentations Compose pipeline
    """
    # Default augmentation parameters
    aug_params = {
        "random_crop": {"scale": (0.8, 1.0)},
        "horizontal_flip": {"p": 0.5},
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.1,
            "p": 0.5,
        },
        "gauss_noise": {"p": 0.1},
    }

    # Override with config if provided
    if augmentation_cfg is not None:
        cfg = dict(augmentation_cfg) if isinstance(augmentation_cfg, DictConfig) else augmentation_cfg
        for key in ["random_crop", "horizontal_flip", "color_jitter", "gauss_noise"]:
            if key in cfg:
                aug_params[key].update(cfg[key])

    # Check if minimal augmentation
    if augmentation_cfg is not None:
        cfg_name = cfg.get("name", "default") if isinstance(cfg, dict) else getattr(augmentation_cfg, "name", "default")
        if cfg_name == "minimal":
            return A.Compose(
                [
                    A.Resize(height=image_size, width=image_size),
                    A.Normalize(mean=mean, std=std),
                    ToTensorV2(),
                ]
            )

    transforms_list = [
        A.RandomResizedCrop(
            size=(image_size, image_size),
            scale=tuple(aug_params["random_crop"]["scale"]),
        ),
        A.HorizontalFlip(p=aug_params["horizontal_flip"]["p"]),
        A.ColorJitter(
            brightness=aug_params["color_jitter"]["brightness"],
            contrast=aug_params["color_jitter"]["contrast"],
            saturation=aug_params["color_jitter"]["saturation"],
            hue=aug_params["color_jitter"]["hue"],
            p=aug_params["color_jitter"]["p"],
        ),
        A.GaussNoise(p=aug_params["gauss_noise"]["p"]),
    ]

    # Add strong augmentations if configured
    if augmentation_cfg is not None:
        cfg = dict(augmentation_cfg) if isinstance(augmentation_cfg, DictConfig) else augmentation_cfg
        if "rotate" in cfg:
            transforms_list.append(
                A.Rotate(limit=cfg["rotate"].get("limit", 30), p=cfg["rotate"].get("p", 0.5))
            )
        if "perspective" in cfg:
            transforms_list.append(
                A.Perspective(scale=cfg["perspective"].get("scale", 0.1), p=cfg["perspective"].get("p", 0.3))
            )
        if "blur" in cfg:
            transforms_list.append(
                A.GaussianBlur(blur_limit=cfg["blur"].get("blur_limit", 7), p=cfg["blur"].get("p", 0.2))
            )
        if "coarse_dropout" in cfg:
            transforms_list.append(
                A.CoarseDropout(
                    max_holes=cfg["coarse_dropout"].get("max_holes", 8),
                    max_height=cfg["coarse_dropout"].get("max_height", 32),
                    max_width=cfg["coarse_dropout"].get("max_width", 32),
                    p=cfg["coarse_dropout"].get("p", 0.3),
                )
            )

    transforms_list.extend([
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    return A.Compose(transforms_list)


def get_val_transforms(
    image_size: int = 224,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """Get validation/test transforms (no augmentation)."""
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )
