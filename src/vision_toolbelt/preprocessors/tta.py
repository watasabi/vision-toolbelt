"""Test-Time Augmentation (TTA) preprocessors."""

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class TTAPreprocessor(nn.Module):
    """Test-Time Augmentation preprocessor.

    Generates multiple augmented versions of an input for TTA.
    Pairs with TTAPostprocessor to merge predictions.

    Args:
        transforms: List of transform functions to apply
        include_original: Whether to include unaugmented input
    """

    def __init__(
        self,
        transforms: list[Callable[[torch.Tensor], torch.Tensor]] | None = None,
        include_original: bool = True,
    ):
        super().__init__()
        self.transforms = transforms or []
        self.include_original = include_original

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Generate augmented versions.

        Args:
            image: Input image (C, H, W)

        Returns:
            List of augmented images
        """
        outputs = []

        if self.include_original:
            outputs.append(image)

        for transform in self.transforms:
            outputs.append(transform(image))

        return outputs

    def get_inverse_transforms(self) -> list[Callable[[torch.Tensor], torch.Tensor]]:
        """Get inverse transforms for each augmentation.

        Override in subclasses to provide proper inverses.
        """
        inverses = []

        if self.include_original:
            inverses.append(lambda x: x)  # Identity

        # Default: assume no inverse needed (identity)
        for _ in self.transforms:
            inverses.append(lambda x: x)

        return inverses


class MultiScalePreprocessor(TTAPreprocessor):
    """Multi-scale TTA preprocessor.

    Generates multiple scaled versions of the input.

    Args:
        scales: List of scale factors (e.g., [0.5, 1.0, 1.5])
        interpolation: Interpolation mode for resizing
    """

    def __init__(
        self,
        scales: list[float] = [0.5, 1.0, 1.5],
        interpolation: str = "bilinear",
    ):
        super().__init__(include_original=False)
        self.scales = scales
        self.interpolation = interpolation

    def forward(self, image: torch.Tensor) -> list[tuple[torch.Tensor, float]]:
        """Generate multi-scale versions.

        Args:
            image: Input image (C, H, W)

        Returns:
            List of (scaled_image, scale) tuples
        """
        outputs = []
        h, w = image.shape[-2:]

        for scale in self.scales:
            if scale == 1.0:
                outputs.append((image, scale))
            else:
                new_h, new_w = int(h * scale), int(w * scale)
                if image.dim() == 3:
                    scaled = F.interpolate(
                        image.unsqueeze(0),
                        size=(new_h, new_w),
                        mode=self.interpolation,
                        align_corners=False if self.interpolation != "nearest" else None,
                    ).squeeze(0)
                else:
                    scaled = F.interpolate(
                        image,
                        size=(new_h, new_w),
                        mode=self.interpolation,
                        align_corners=False if self.interpolation != "nearest" else None,
                    )
                outputs.append((scaled, scale))

        return outputs

    def inverse_scale_boxes(
        self,
        boxes: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Scale boxes back to original image size.

        Args:
            boxes: Boxes in scaled coordinates (N, 4)
            scale: Scale factor used

        Returns:
            Boxes in original coordinates
        """
        return boxes / scale

    def inverse_scale_heatmaps(
        self,
        heatmaps: torch.Tensor,
        original_size: tuple[int, int],
    ) -> torch.Tensor:
        """Resize heatmaps back to original size.

        Args:
            heatmaps: Heatmaps at scaled size
            original_size: Original (H, W)

        Returns:
            Heatmaps at original size
        """
        return F.interpolate(
            heatmaps.unsqueeze(0) if heatmaps.dim() == 3 else heatmaps,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0) if heatmaps.dim() == 3 else F.interpolate(
            heatmaps,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )


class FlipPreprocessor(TTAPreprocessor):
    """Flip TTA preprocessor.

    Generates flipped versions of the input.

    Args:
        horizontal: Include horizontal flip
        vertical: Include vertical flip
        include_original: Include unflipped version
    """

    def __init__(
        self,
        horizontal: bool = True,
        vertical: bool = False,
        include_original: bool = True,
    ):
        super().__init__(include_original=include_original)
        self.horizontal = horizontal
        self.vertical = vertical

        # Build transforms
        transforms = []
        if horizontal:
            transforms.append(lambda x: torch.flip(x, dims=[-1]))
        if vertical:
            transforms.append(lambda x: torch.flip(x, dims=[-2]))
        if horizontal and vertical:
            transforms.append(lambda x: torch.flip(x, dims=[-2, -1]))

        self.transforms = transforms

    def forward(self, image: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        """Generate flipped versions.

        Args:
            image: Input image (C, H, W)

        Returns:
            List of (image, flip_type) tuples
        """
        outputs = []

        if self.include_original:
            outputs.append((image, "none"))

        if self.horizontal:
            outputs.append((torch.flip(image, dims=[-1]), "horizontal"))

        if self.vertical:
            outputs.append((torch.flip(image, dims=[-2]), "vertical"))

        if self.horizontal and self.vertical:
            outputs.append((torch.flip(image, dims=[-2, -1]), "both"))

        return outputs

    def inverse_flip_boxes(
        self,
        boxes: torch.Tensor,
        flip_type: str,
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        """Flip boxes back to original orientation.

        Args:
            boxes: Boxes (N, 4) in [x1, y1, x2, y2] format
            flip_type: Type of flip applied
            image_size: (H, W) of image

        Returns:
            Boxes in original orientation
        """
        H, W = image_size
        boxes = boxes.clone()

        if flip_type in ("horizontal", "both"):
            # Flip x coordinates
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]

        if flip_type in ("vertical", "both"):
            # Flip y coordinates
            boxes[:, [1, 3]] = H - boxes[:, [3, 1]]

        return boxes

    def inverse_flip_keypoints(
        self,
        keypoints: torch.Tensor,
        flip_type: str,
        image_size: tuple[int, int],
        flip_pairs: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """Flip keypoints back to original orientation.

        Args:
            keypoints: Keypoints (N, K, 2) or (K, 2) in [x, y] format
            flip_type: Type of flip applied
            image_size: (H, W) of image
            flip_pairs: List of (left, right) keypoint index pairs to swap

        Returns:
            Keypoints in original orientation
        """
        H, W = image_size
        keypoints = keypoints.clone()

        if flip_type in ("horizontal", "both"):
            keypoints[..., 0] = W - keypoints[..., 0]
            # Swap left-right keypoints
            if flip_pairs:
                for left, right in flip_pairs:
                    keypoints[..., [left, right], :] = keypoints[..., [right, left], :]

        if flip_type in ("vertical", "both"):
            keypoints[..., 1] = H - keypoints[..., 1]

        return keypoints

    def inverse_flip_heatmaps(
        self,
        heatmaps: torch.Tensor,
        flip_type: str,
        flip_pairs: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """Flip heatmaps back to original orientation.

        Args:
            heatmaps: Heatmaps (K, H, W) or (B, K, H, W)
            flip_type: Type of flip applied
            flip_pairs: List of (left, right) keypoint index pairs

        Returns:
            Heatmaps in original orientation
        """
        if flip_type in ("horizontal", "both"):
            heatmaps = torch.flip(heatmaps, dims=[-1])
            if flip_pairs:
                # Swap channels for left-right keypoints
                for left, right in flip_pairs:
                    if heatmaps.dim() == 3:
                        heatmaps[[left, right]] = heatmaps[[right, left]]
                    else:
                        heatmaps[:, [left, right]] = heatmaps[:, [right, left]]

        if flip_type in ("vertical", "both"):
            heatmaps = torch.flip(heatmaps, dims=[-2])

        return heatmaps

