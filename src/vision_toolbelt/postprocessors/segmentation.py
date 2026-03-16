"""Postprocessors for segmentation tasks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskPostprocessor(nn.Module):
    """Basic mask postprocessing.

    Handles resizing, thresholding, and refinement of segmentation masks.

    Args:
        threshold: Probability threshold for binary mask
        output_size: Optional target output size (H, W)
        interpolation: Interpolation mode for resizing
    """

    def __init__(
        self,
        threshold: float = 0.5,
        output_size: tuple[int, int] | None = None,
        interpolation: str = "bilinear",
    ):
        super().__init__()
        self.threshold = threshold
        self.output_size = output_size
        self.interpolation = interpolation

    def forward(
        self,
        masks: torch.Tensor,
        original_sizes: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Process masks.

        Args:
            masks: Mask logits or probabilities (B, C, H, W) or (B, H, W)
            original_sizes: Optional list of (H, W) per image for variable-size output

        Returns:
            Binary masks at target size
        """
        # Apply sigmoid if logits
        if masks.min() < 0 or masks.max() > 1:
            masks = torch.sigmoid(masks)

        # Resize if needed
        if self.output_size is not None:
            masks = F.interpolate(
                masks if masks.dim() == 4 else masks.unsqueeze(1),
                size=self.output_size,
                mode=self.interpolation,
                align_corners=False if self.interpolation != "nearest" else None,
            )
            if masks.dim() == 4 and masks.shape[1] == 1:
                masks = masks.squeeze(1)

        # Handle variable-size outputs
        if original_sizes is not None:
            outputs = []
            for i, (h, w) in enumerate(original_sizes):
                mask = masks[i:i+1] if masks.dim() == 4 else masks[i:i+1].unsqueeze(1)
                resized = F.interpolate(
                    mask,
                    size=(h, w),
                    mode=self.interpolation,
                    align_corners=False if self.interpolation != "nearest" else None,
                )
                binary = (resized > self.threshold).squeeze()
                outputs.append(binary)
            return outputs

        # Threshold
        return (masks > self.threshold).float()


class SemanticPostprocessor(nn.Module):
    """Postprocessor for semantic segmentation.

    Args:
        num_classes: Number of semantic classes
        ignore_index: Index to ignore (e.g., 255 for boundaries)
        output_size: Optional target output size
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        output_size: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.output_size = output_size

    def forward(
        self,
        logits: torch.Tensor,
        original_sizes: list[tuple[int, int]] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Process semantic segmentation output.

        Args:
            logits: Class logits (B, C, H, W)
            original_sizes: Optional list of original sizes

        Returns:
            Predicted class indices (B, H, W) or list of (H, W)
        """
        # Resize if needed
        if self.output_size is not None:
            logits = F.interpolate(
                logits,
                size=self.output_size,
                mode="bilinear",
                align_corners=False,
            )

        # Get predictions
        preds = logits.argmax(dim=1)

        # Handle variable sizes
        if original_sizes is not None:
            outputs = []
            for i, (h, w) in enumerate(original_sizes):
                pred = F.interpolate(
                    preds[i:i+1].unsqueeze(1).float(),
                    size=(h, w),
                    mode="nearest",
                ).squeeze().long()
                outputs.append(pred)
            return outputs

        return preds

    def get_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Get class probabilities.

        Args:
            logits: Class logits (B, C, H, W)

        Returns:
            Class probabilities (B, C, H, W)
        """
        return F.softmax(logits, dim=1)


class InstancePostprocessor(nn.Module):
    """Postprocessor for instance segmentation.

    Combines detection outputs with mask predictions.

    Args:
        mask_threshold: Threshold for binary masks
        score_threshold: Minimum detection score
        nms_threshold: IoU threshold for mask NMS
        max_instances: Maximum instances per image
    """

    def __init__(
        self,
        mask_threshold: float = 0.5,
        score_threshold: float = 0.05,
        nms_threshold: float = 0.5,
        max_instances: int = 100,
    ):
        super().__init__()
        self.mask_threshold = mask_threshold
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_instances = max_instances

    def forward(
        self,
        masks: torch.Tensor,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        image_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Process instance segmentation output.

        Args:
            masks: Instance masks (N, 1, H, W) or (N, H, W)
            boxes: Detection boxes (N, 4)
            scores: Detection scores (N,)
            labels: Class labels (N,)
            image_size: Original image size (H, W)

        Returns:
            Dict with 'masks', 'boxes', 'scores', 'labels'
        """
        device = masks.device

        # Filter by score
        mask = scores > self.score_threshold
        if not mask.any():
            return {
                "masks": torch.empty((0, *image_size), device=device),
                "boxes": torch.empty((0, 4), device=device),
                "scores": torch.empty(0, device=device),
                "labels": torch.empty(0, device=device, dtype=torch.long),
            }

        masks = masks[mask]
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]

        # Resize masks to image size
        if masks.dim() == 3:
            masks = masks.unsqueeze(1)
        masks = F.interpolate(
            masks,
            size=image_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        # Apply threshold
        masks = masks > self.mask_threshold

        # Limit instances
        if len(masks) > self.max_instances:
            order = scores.argsort(descending=True)[:self.max_instances]
            masks = masks[order]
            boxes = boxes[order]
            scores = scores[order]
            labels = labels[order]

        return {
            "masks": masks,
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
        }


class PanopticPostprocessor(nn.Module):
    """Postprocessor for panoptic segmentation.

    Combines stuff (semantic) and things (instance) predictions.

    Args:
        num_stuff_classes: Number of stuff classes
        num_thing_classes: Number of thing classes
        stuff_threshold: Threshold for stuff predictions
        thing_score_threshold: Minimum score for things
        overlap_threshold: Threshold for resolving overlaps
    """

    def __init__(
        self,
        num_stuff_classes: int,
        num_thing_classes: int,
        stuff_threshold: float = 0.5,
        thing_score_threshold: float = 0.5,
        overlap_threshold: float = 0.5,
    ):
        super().__init__()
        self.num_stuff_classes = num_stuff_classes
        self.num_thing_classes = num_thing_classes
        self.stuff_threshold = stuff_threshold
        self.thing_score_threshold = thing_score_threshold
        self.overlap_threshold = overlap_threshold

    def forward(
        self,
        semantic_logits: torch.Tensor,
        instance_masks: torch.Tensor,
        instance_scores: torch.Tensor,
        instance_labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Process panoptic segmentation output.

        Args:
            semantic_logits: Semantic predictions (B, C, H, W)
            instance_masks: Instance masks (N, H, W)
            instance_scores: Instance scores (N,)
            instance_labels: Instance class labels (N,)

        Returns:
            Dict with 'panoptic_seg' (B, H, W) and 'segments_info'
        """
        B, C, H, W = semantic_logits.shape
        device = semantic_logits.device

        # Get semantic predictions
        semantic_probs = F.softmax(semantic_logits, dim=1)
        semantic_preds = semantic_probs.argmax(dim=1)

        # Initialize panoptic output
        panoptic_seg = torch.zeros((B, H, W), device=device, dtype=torch.long)
        segments_info = []

        # Process stuff classes first
        segment_id = 1
        for cls_id in range(self.num_stuff_classes):
            mask = (semantic_preds[0] == cls_id) & (semantic_probs[0, cls_id] > self.stuff_threshold)
            if mask.sum() > 0:
                panoptic_seg[0][mask] = segment_id
                segments_info.append({
                    "id": segment_id,
                    "category_id": cls_id,
                    "isthing": False,
                    "area": mask.sum().item(),
                })
                segment_id += 1

        # Process thing instances
        # Filter by score
        valid = instance_scores > self.thing_score_threshold
        if valid.any():
            valid_masks = instance_masks[valid]
            valid_scores = instance_scores[valid]
            valid_labels = instance_labels[valid]

            # Sort by score
            order = valid_scores.argsort(descending=True)
            valid_masks = valid_masks[order]
            valid_labels = valid_labels[order]

            for mask, label in zip(valid_masks, valid_labels):
                # Check overlap with existing
                existing_mask = panoptic_seg[0] > 0
                overlap = (mask & existing_mask).sum() / (mask.sum() + 1e-6)

                if overlap < self.overlap_threshold:
                    panoptic_seg[0][mask] = segment_id
                    segments_info.append({
                        "id": segment_id,
                        "category_id": label.item() + self.num_stuff_classes,
                        "isthing": True,
                        "area": mask.sum().item(),
                    })
                    segment_id += 1

        return {
            "panoptic_seg": panoptic_seg,
            "segments_info": segments_info,
        }


class DenseCRFPostprocessor(nn.Module):
    """Dense CRF postprocessing for segmentation refinement.

    Note: This is a simplified version. For full CRF, use pydensecrf.

    Args:
        num_iterations: Number of mean-field iterations
        bilateral_weight: Weight for bilateral term
        spatial_weight: Weight for spatial term
    """

    def __init__(
        self,
        num_iterations: int = 5,
        bilateral_weight: float = 10.0,
        spatial_weight: float = 3.0,
    ):
        super().__init__()
        self.num_iterations = num_iterations
        self.bilateral_weight = bilateral_weight
        self.spatial_weight = spatial_weight

    def forward(
        self,
        logits: torch.Tensor,
        image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply simplified CRF refinement.

        Args:
            logits: Class logits (B, C, H, W)
            image: Original image for bilateral term (B, 3, H, W)

        Returns:
            Refined logits (B, C, H, W)
        """
        # Simplified: just apply softmax with temperature
        # For real CRF, use pydensecrf library
        probs = F.softmax(logits, dim=1)

        if image is not None:
            # Apply spatial smoothing using the image as guide
            for _ in range(self.num_iterations):
                # Gaussian blur as approximation of mean-field
                probs = F.avg_pool2d(
                    probs,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
                # Re-normalize
                probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-7)

        return probs

