"""Common preprocessors for various tasks."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class PadToBatch(nn.Module):
    """Pad images to the same size for batching.

    Handles variable-sized inputs by padding to the maximum size in the batch.

    Args:
        pad_value: Value to use for padding (default 0)
        size_divisible: Make padded size divisible by this value (default 32)
        pad_mode: Padding mode ('constant', 'reflect', 'replicate')
    """

    def __init__(
        self,
        pad_value: float = 0.0,
        size_divisible: int = 32,
        pad_mode: str = "constant",
    ):
        super().__init__()
        self.pad_value = pad_value
        self.size_divisible = size_divisible
        self.pad_mode = pad_mode

    def forward(self, images: list[torch.Tensor]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Pad images to batch.

        Args:
            images: List of tensors (C, H, W) with potentially different sizes

        Returns:
            batched: Batched tensor (B, C, H_max, W_max)
            original_sizes: List of original (H, W) for each image
        """
        if not images:
            raise ValueError("Empty image list")

        # Get original sizes
        original_sizes = [(img.shape[-2], img.shape[-1]) for img in images]

        # Find max size
        max_h = max(h for h, w in original_sizes)
        max_w = max(w for h, w in original_sizes)

        # Make divisible
        if self.size_divisible > 1:
            max_h = ((max_h + self.size_divisible - 1) // self.size_divisible) * self.size_divisible
            max_w = ((max_w + self.size_divisible - 1) // self.size_divisible) * self.size_divisible

        # Pad images
        batched = []
        for img in images:
            h, w = img.shape[-2:]
            pad_h = max_h - h
            pad_w = max_w - w

            # Pad: (left, right, top, bottom)
            padding = (0, pad_w, 0, pad_h)

            if self.pad_mode == "constant":
                padded = F.pad(img, padding, mode="constant", value=self.pad_value)
            else:
                padded = F.pad(img, padding, mode=self.pad_mode)

            batched.append(padded)

        return torch.stack(batched), original_sizes

    def unpad(
        self,
        batched: torch.Tensor,
        original_sizes: list[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """Remove padding to restore original sizes.

        Args:
            batched: Batched tensor (B, *, H, W)
            original_sizes: List of original (H, W) for each image

        Returns:
            List of tensors with original sizes
        """
        outputs = []
        for i, (h, w) in enumerate(original_sizes):
            outputs.append(batched[i, ..., :h, :w])
        return outputs


class ModelSpecificNorm(nn.Module):
    """Apply model-specific normalization.

    Different pretrained models expect different normalization.
    This class provides a unified interface.

    Args:
        mean: Normalization mean (per channel)
        std: Normalization std (per channel)
        inplace: Whether to normalize in-place
    """

    def __init__(
        self,
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] = (0.229, 0.224, 0.225),
        inplace: bool = False,
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(-1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(-1, 1, 1))
        self.inplace = inplace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor.

        Args:
            x: Input tensor (B, C, H, W) in range [0, 1]

        Returns:
            Normalized tensor
        """
        if not self.inplace:
            x = x.clone()

        x.sub_(self.mean).div_(self.std)
        return x

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse normalization.

        Args:
            x: Normalized tensor

        Returns:
            Tensor in range [0, 1]
        """
        return x * self.std + self.mean


class ImageNetNorm(ModelSpecificNorm):
    """ImageNet normalization (default for most timm models)."""

    def __init__(self, inplace: bool = False):
        super().__init__(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            inplace=inplace,
        )


class CLIPNorm(ModelSpecificNorm):
    """CLIP model normalization."""

    def __init__(self, inplace: bool = False):
        super().__init__(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
            inplace=inplace,
        )


class DINOv2Norm(ModelSpecificNorm):
    """DINOv2 model normalization (same as ImageNet)."""

    def __init__(self, inplace: bool = False):
        super().__init__(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            inplace=inplace,
        )


class OpenCLIPNorm(ModelSpecificNorm):
    """OpenCLIP normalization (same as CLIP)."""

    def __init__(self, inplace: bool = False):
        super().__init__(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
            inplace=inplace,
        )


def get_normalization(
    model_type: Literal["imagenet", "clip", "dinov2", "openclip"] = "imagenet",
    inplace: bool = False,
) -> ModelSpecificNorm:
    """Get normalization for a specific model type.

    Args:
        model_type: Type of model normalization
        inplace: Whether to normalize in-place

    Returns:
        ModelSpecificNorm instance
    """
    normalizations = {
        "imagenet": ImageNetNorm,
        "clip": CLIPNorm,
        "dinov2": DINOv2Norm,
        "openclip": OpenCLIPNorm,
    }

    if model_type not in normalizations:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(normalizations.keys())}")

    return normalizations[model_type](inplace=inplace)

