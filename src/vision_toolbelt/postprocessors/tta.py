"""Test-Time Augmentation postprocessors for merging predictions."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TTAPostprocessor(nn.Module):
    """Base class for TTA postprocessing.

    Merges predictions from multiple augmented inputs.
    """

    def forward(self, predictions: list) -> torch.Tensor:
        """Merge predictions.

        Args:
            predictions: List of predictions from augmented inputs

        Returns:
            Merged prediction
        """
        raise NotImplementedError


class ClassificationTTA(TTAPostprocessor):
    """TTA postprocessor for classification.

    Merges class probabilities or logits from multiple predictions.

    Args:
        method: Merge method ('mean', 'max', 'geometric_mean')
        use_softmax: Whether to apply softmax before merging
    """

    def __init__(
        self,
        method: str = "mean",
        use_softmax: bool = True,
    ):
        super().__init__()
        self.method = method
        self.use_softmax = use_softmax

    def forward(
        self,
        predictions: list[torch.Tensor],
    ) -> torch.Tensor:
        """Merge classification predictions.

        Args:
            predictions: List of logits/probs (each B, C)

        Returns:
            Merged predictions (B, C)
        """
        # Stack predictions
        preds = torch.stack(predictions, dim=0)  # (N, B, C)

        # Apply softmax if needed
        if self.use_softmax:
            preds = F.softmax(preds, dim=-1)

        # Merge
        if self.method == "mean":
            merged = preds.mean(dim=0)
        elif self.method == "max":
            merged = preds.max(dim=0).values
        elif self.method == "geometric_mean":
            # Geometric mean in log space
            log_preds = torch.log(preds + 1e-7)
            merged = torch.exp(log_preds.mean(dim=0))
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return merged


class DetectionTTA(TTAPostprocessor):
    """TTA postprocessor for object detection.

    Merges detections from multiple augmented inputs using NMS.

    Args:
        iou_threshold: IoU threshold for merging
        score_threshold: Minimum score threshold
        max_detections: Maximum detections to keep
        merge_method: How to merge overlapping boxes ('nms', 'soft_nms', 'wbf')
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        max_detections: int = 100,
        merge_method: str = "nms",
    ):
        super().__init__()
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.max_detections = max_detections
        self.merge_method = merge_method

    def forward(
        self,
        predictions: list[dict[str, torch.Tensor]],
        inverse_transforms: list | None = None,
    ) -> dict[str, torch.Tensor]:
        """Merge detection predictions.

        Args:
            predictions: List of dicts with 'boxes', 'scores', 'labels'
            inverse_transforms: Functions to transform boxes back to original space

        Returns:
            Merged predictions dict
        """
        device = predictions[0]["boxes"].device

        # Collect all boxes
        all_boxes = []
        all_scores = []
        all_labels = []

        for i, pred in enumerate(predictions):
            boxes = pred["boxes"]
            scores = pred["scores"]
            labels = pred["labels"]

            # Apply inverse transform if provided
            if inverse_transforms is not None and inverse_transforms[i] is not None:
                boxes = inverse_transforms[i](boxes)

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)

        if not all_boxes or all(len(b) == 0 for b in all_boxes):
            return {
                "boxes": torch.empty((0, 4), device=device),
                "scores": torch.empty(0, device=device),
                "labels": torch.empty(0, device=device, dtype=torch.long),
            }

        # Concatenate
        boxes = torch.cat([b for b in all_boxes if len(b) > 0])
        scores = torch.cat([s for s in all_scores if len(s) > 0])
        labels = torch.cat([l for l in all_labels if len(l) > 0])

        # Filter by score
        mask = scores > self.score_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]

        if len(boxes) == 0:
            return {
                "boxes": torch.empty((0, 4), device=device),
                "scores": torch.empty(0, device=device),
                "labels": torch.empty(0, device=device, dtype=torch.long),
            }

        # Apply NMS or WBF
        if self.merge_method == "wbf":
            return self._weighted_boxes_fusion(boxes, scores, labels)
        else:
            return self._nms_merge(boxes, scores, labels)

    def _nms_merge(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Merge with standard NMS."""
        from torchvision.ops import batched_nms

        keep = batched_nms(boxes, scores, labels, self.iou_threshold)

        if len(keep) > self.max_detections:
            keep = keep[: self.max_detections]

        return {
            "boxes": boxes[keep],
            "scores": scores[keep],
            "labels": labels[keep],
        }

    def _weighted_boxes_fusion(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Merge with Weighted Boxes Fusion.

        Combines overlapping boxes by weighted average.
        """
        device = boxes.device

        # Sort by score
        order = scores.argsort(descending=True)
        boxes = boxes[order]
        scores = scores[order]
        labels = labels[order]

        fused_boxes = []
        fused_scores = []
        fused_labels = []
        used = torch.zeros(len(boxes), dtype=torch.bool, device=device)

        for i in range(len(boxes)):
            if used[i]:
                continue

            # Find overlapping boxes of same class
            same_class = labels == labels[i]
            ious = self._box_iou(boxes[i:i+1], boxes)[0]

            # Overlapping and same class
            overlap = (ious > self.iou_threshold) & same_class & ~used

            if overlap.sum() > 0:
                # Weighted average of overlapping boxes
                overlap_boxes = boxes[overlap]
                overlap_scores = scores[overlap]

                weights = overlap_scores / overlap_scores.sum()
                fused_box = (overlap_boxes * weights.unsqueeze(-1)).sum(dim=0)
                fused_score = overlap_scores.mean()

                fused_boxes.append(fused_box)
                fused_scores.append(fused_score)
                fused_labels.append(labels[i])

                used[overlap] = True
            else:
                fused_boxes.append(boxes[i])
                fused_scores.append(scores[i])
                fused_labels.append(labels[i])
                used[i] = True

        if not fused_boxes:
            return {
                "boxes": torch.empty((0, 4), device=device),
                "scores": torch.empty(0, device=device),
                "labels": torch.empty(0, device=device, dtype=torch.long),
            }

        return {
            "boxes": torch.stack(fused_boxes),
            "scores": torch.stack(fused_scores),
            "labels": torch.stack(fused_labels),
        }

    def _box_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Compute IoU between box sets."""
        from torchvision.ops import box_iou
        return box_iou(boxes1, boxes2)


class SegmentationTTA(TTAPostprocessor):
    """TTA postprocessor for segmentation.

    Merges segmentation masks from multiple predictions.

    Args:
        method: Merge method ('mean', 'max', 'voting')
        threshold: Threshold for binary segmentation
    """

    def __init__(
        self,
        method: str = "mean",
        threshold: float = 0.5,
    ):
        super().__init__()
        self.method = method
        self.threshold = threshold

    def forward(
        self,
        predictions: list[torch.Tensor],
        inverse_transforms: list | None = None,
    ) -> torch.Tensor:
        """Merge segmentation predictions.

        Args:
            predictions: List of mask predictions (each B, C, H, W)
            inverse_transforms: Functions to transform masks back

        Returns:
            Merged mask predictions (B, C, H, W)
        """
        # Apply inverse transforms if provided
        if inverse_transforms is not None:
            transformed = []
            for pred, inv_fn in zip(predictions, inverse_transforms):
                if inv_fn is not None:
                    pred = inv_fn(pred)
                transformed.append(pred)
            predictions = transformed

        # Ensure all predictions have same size (resize to first)
        target_size = predictions[0].shape[-2:]
        aligned_preds = []
        for pred in predictions:
            if pred.shape[-2:] != target_size:
                pred = F.interpolate(pred, size=target_size, mode="bilinear", align_corners=False)
            aligned_preds.append(pred)

        # Stack predictions
        preds = torch.stack(aligned_preds, dim=0)  # (N, B, C, H, W)

        # Merge
        if self.method == "mean":
            merged = preds.mean(dim=0)
        elif self.method == "max":
            merged = preds.max(dim=0).values
        elif self.method == "voting":
            # Majority voting for each pixel
            binary = (preds > self.threshold).float()
            merged = (binary.mean(dim=0) > 0.5).float()
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return merged


class EmbeddingTTA(TTAPostprocessor):
    """TTA postprocessor for embeddings.

    Aggregates embeddings from multiple augmented views.

    Args:
        method: Aggregation method ('mean', 'concat', 'gem')
        normalize: Whether to L2 normalize output
    """

    def __init__(
        self,
        method: str = "mean",
        normalize: bool = True,
    ):
        super().__init__()
        self.method = method
        self.normalize = normalize

    def forward(
        self,
        predictions: list[torch.Tensor],
    ) -> torch.Tensor:
        """Aggregate embedding predictions.

        Args:
            predictions: List of embeddings (each B, D)

        Returns:
            Aggregated embedding (B, D) or (B, D*N) for concat
        """
        # Stack
        preds = torch.stack(predictions, dim=1)  # (B, N, D)

        # Aggregate
        if self.method == "mean":
            merged = preds.mean(dim=1)
        elif self.method == "concat":
            merged = preds.view(preds.shape[0], -1)
        elif self.method == "gem":
            p = 3.0
            preds = preds.clamp(min=1e-6)
            merged = preds.pow(p).mean(dim=1).pow(1.0 / p)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        if self.normalize:
            merged = F.normalize(merged, p=2, dim=-1)

        return merged

