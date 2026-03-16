"""Preprocessors for object detection tasks."""

import random
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class Letterbox(nn.Module):
    """Letterbox resize maintaining aspect ratio.

    Resizes image to target size while maintaining aspect ratio,
    adding padding as needed. Standard for YOLO-style detection.

    Args:
        target_size: Target size (H, W) or single int for square
        pad_value: Value for padding (default 114/255 gray)
        auto: Automatically adjust padding to be divisible
        scale_fill: Scale to fill (no padding, may distort)
        scale_up: Allow scaling up (default True)
        stride: Make output divisible by stride
    """

    def __init__(
        self,
        target_size: int | tuple[int, int] = 640,
        pad_value: float = 114 / 255,
        auto: bool = False,
        scale_fill: bool = False,
        scale_up: bool = True,
        stride: int = 32,
    ):
        super().__init__()
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        self.target_size = target_size
        self.pad_value = pad_value
        self.auto = auto
        self.scale_fill = scale_fill
        self.scale_up = scale_up
        self.stride = stride

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[float, float], tuple[int, int]]:
        """Apply letterbox resize.

        Args:
            image: Input image (C, H, W)

        Returns:
            resized: Letterboxed image (C, target_H, target_W)
            ratio: Scale ratios (ratio_w, ratio_h)
            padding: Padding applied (pad_w, pad_h)
        """
        h, w = image.shape[-2:]
        target_h, target_w = self.target_size

        # Calculate scale ratio
        ratio = min(target_h / h, target_w / w)
        if not self.scale_up:
            ratio = min(ratio, 1.0)

        # New unpadded size
        new_h, new_w = int(round(h * ratio)), int(round(w * ratio))
        ratio_h, ratio_w = new_h / h, new_w / w

        # Calculate padding
        pad_h, pad_w = target_h - new_h, target_w - new_w

        if self.auto:
            # Minimum rectangle padding
            pad_h, pad_w = pad_h % self.stride, pad_w % self.stride
        elif self.scale_fill:
            # Stretch to fill
            pad_h, pad_w = 0, 0
            new_h, new_w = target_h, target_w
            ratio_h, ratio_w = target_h / h, target_w / w

        # Divide padding evenly
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # Resize
        if image.dim() == 3:
            image = image.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False

        resized = F.interpolate(
            image, size=(new_h, new_w), mode="bilinear", align_corners=False
        )

        # Pad
        resized = F.pad(
            resized,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=self.pad_value,
        )

        if squeeze:
            resized = resized.squeeze(0)

        return resized, (ratio_w, ratio_h), (pad_left, pad_top)

    def inverse_transform_boxes(
        self,
        boxes: torch.Tensor,
        ratio: tuple[float, float],
        padding: tuple[int, int],
    ) -> torch.Tensor:
        """Transform boxes back to original image coordinates.

        Args:
            boxes: Boxes in letterboxed coordinates (N, 4) [x1, y1, x2, y2]
            ratio: Scale ratios from forward
            padding: Padding from forward

        Returns:
            Boxes in original image coordinates
        """
        ratio_w, ratio_h = ratio
        pad_w, pad_h = padding

        boxes = boxes.clone()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / ratio_w
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / ratio_h

        return boxes


class LetterboxResize(Letterbox):
    """Alias for Letterbox with clearer naming."""

    pass


class MosaicPreprocessor(nn.Module):
    """Mosaic augmentation for detection.

    Combines 4 images into a single mosaic image.
    Commonly used in YOLO training.

    Args:
        target_size: Output size (H, W)
        pad_value: Padding value
    """

    def __init__(
        self,
        target_size: int | tuple[int, int] = 640,
        pad_value: float = 114 / 255,
    ):
        super().__init__()
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        self.target_size = target_size
        self.pad_value = pad_value

    def forward(
        self,
        images: list[torch.Tensor],
        boxes_list: list[torch.Tensor] | None = None,
        labels_list: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Create mosaic from 4 images.

        Args:
            images: List of 4 images (C, H, W)
            boxes_list: Optional list of boxes for each image
            labels_list: Optional list of labels for each image

        Returns:
            mosaic: Combined image (C, target_H, target_W)
            combined_boxes: Combined boxes (N, 4) or None
            combined_labels: Combined labels (N,) or None
        """
        assert len(images) == 4, "Mosaic requires exactly 4 images"

        target_h, target_w = self.target_size
        center_y, center_x = target_h // 2, target_w // 2

        # Random center offset
        center_y = int(random.uniform(0.3, 0.7) * target_h)
        center_x = int(random.uniform(0.3, 0.7) * target_w)

        C = images[0].shape[0]
        mosaic = torch.full(
            (C, target_h, target_w),
            self.pad_value,
            dtype=images[0].dtype,
            device=images[0].device,
        )

        combined_boxes = []
        combined_labels = []

        # Position each image in the mosaic
        positions = [
            (0, 0, center_x, center_y),  # top-left
            (center_x, 0, target_w, center_y),  # top-right
            (0, center_y, center_x, target_h),  # bottom-left
            (center_x, center_y, target_w, target_h),  # bottom-right
        ]

        for i, (img, (x1, y1, x2, y2)) in enumerate(zip(images, positions)):
            h, w = img.shape[-2:]
            crop_h, crop_w = y2 - y1, x2 - x1

            # Calculate placement
            if h > crop_h:
                # Crop vertically
                offset_y = random.randint(0, h - crop_h)
                img = img[:, offset_y : offset_y + crop_h, :]
                h = crop_h
            if w > crop_w:
                # Crop horizontally
                offset_x = random.randint(0, w - crop_w)
                img = img[:, :, offset_x : offset_x + crop_w]
                w = crop_w

            # Place in mosaic
            place_y = y1 + (crop_h - h) // 2
            place_x = x1 + (crop_w - w) // 2
            mosaic[:, place_y : place_y + h, place_x : place_x + w] = img

            # Transform boxes if provided
            if boxes_list is not None and len(boxes_list) > i:
                boxes = boxes_list[i].clone()
                # Adjust for placement
                boxes[:, [0, 2]] += place_x
                boxes[:, [1, 3]] += place_y
                # Clip to mosaic region
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(x1, x2)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(y1, y2)
                combined_boxes.append(boxes)

                if labels_list is not None and len(labels_list) > i:
                    combined_labels.append(labels_list[i])

        # Combine boxes and labels
        if combined_boxes:
            combined_boxes = torch.cat(combined_boxes, dim=0)
            # Filter invalid boxes
            valid = (combined_boxes[:, 2] > combined_boxes[:, 0]) & (
                combined_boxes[:, 3] > combined_boxes[:, 1]
            )
            combined_boxes = combined_boxes[valid]
        else:
            combined_boxes = None

        if combined_labels:
            combined_labels = torch.cat(combined_labels, dim=0)
            if combined_boxes is not None:
                combined_labels = combined_labels[valid]
        else:
            combined_labels = None

        return mosaic, combined_boxes, combined_labels


class CutoutPreprocessor(nn.Module):
    """Cutout augmentation for detection/classification.

    Randomly masks out square regions of the input.

    Paper: "Improved Regularization of Convolutional Neural Networks with Cutout"
    https://arxiv.org/abs/1708.04552

    Args:
        num_holes: Number of holes to cut
        hole_size: Size of each hole (H, W) or single int
        fill_value: Value to fill holes with
        prob: Probability of applying cutout
    """

    def __init__(
        self,
        num_holes: int = 1,
        hole_size: int | tuple[int, int] = 64,
        fill_value: float = 0.0,
        prob: float = 0.5,
    ):
        super().__init__()
        self.num_holes = num_holes
        if isinstance(hole_size, int):
            hole_size = (hole_size, hole_size)
        self.hole_size = hole_size
        self.fill_value = fill_value
        self.prob = prob

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Apply cutout.

        Args:
            image: Input image (C, H, W) or (B, C, H, W)

        Returns:
            Image with random holes
        """
        if random.random() > self.prob:
            return image

        if image.dim() == 3:
            image = image.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False

        B, C, H, W = image.shape
        hole_h, hole_w = self.hole_size

        image = image.clone()

        for _ in range(self.num_holes):
            # Random position
            y = random.randint(0, H - 1)
            x = random.randint(0, W - 1)

            y1 = max(0, y - hole_h // 2)
            y2 = min(H, y + hole_h // 2)
            x1 = max(0, x - hole_w // 2)
            x2 = min(W, x + hole_w // 2)

            image[:, :, y1:y2, x1:x2] = self.fill_value

        if squeeze:
            image = image.squeeze(0)

        return image


class MixupPreprocessor(nn.Module):
    """Mixup augmentation for classification/detection.

    Blends two images and their labels.

    Paper: "mixup: Beyond Empirical Risk Minimization"
    https://arxiv.org/abs/1710.09412

    Args:
        alpha: Beta distribution parameter
        prob: Probability of applying mixup
    """

    def __init__(self, alpha: float = 1.0, prob: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.prob = prob

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        label1: torch.Tensor | None = None,
        label2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        """Apply mixup.

        Args:
            image1: First image
            image2: Second image
            label1: First label (optional)
            label2: Second label (optional)

        Returns:
            mixed_image: Blended image
            mixed_label: Blended label (soft labels) or None
            lam: Mixing coefficient
        """
        if random.random() > self.prob:
            return image1, label1, 1.0

        # Sample mixing coefficient
        lam = random.betavariate(self.alpha, self.alpha)

        # Mix images
        mixed_image = lam * image1 + (1 - lam) * image2

        # Mix labels (for classification)
        mixed_label = None
        if label1 is not None and label2 is not None:
            mixed_label = lam * label1 + (1 - lam) * label2

        return mixed_image, mixed_label, lam

