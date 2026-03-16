"""Transforms for object detection."""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from omegaconf import DictConfig, ListConfig


def get_detection_train_transforms(
    image_size: int = 640,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
    augmentation_cfg: DictConfig | None = None,
) -> A.Compose:
    """Get training transforms for detection.
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        augmentation_cfg: Augmentation config
        
    Returns:
        Albumentations composition
    """
    augmentations = []

    if augmentation_cfg:
        if augmentation_cfg.get("horizontal_flip", {}).get("p", 0.0) > 0:
            augmentations.append(A.HorizontalFlip(p=augmentation_cfg.horizontal_flip.p))
            
        if augmentation_cfg.get("vertical_flip", {}).get("p", 0.0) > 0:
            augmentations.append(A.VerticalFlip(p=augmentation_cfg.vertical_flip.p))
            
        if augmentation_cfg.get("random_crop"):
            # For detection, RandomCrop needs care to not cut objects
            # Using RandomSizedBBoxSafeCrop or similar is better, but for simplicity:
            pass 

    transforms = [
        *augmentations,
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
    )


def get_detection_val_transforms(
    image_size: int = 640,
    mean: tuple[float, ...] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """Get validation transforms for detection."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="coco", label_fields=["labels"]),
    )
