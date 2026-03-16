"""Detection postprocessors for NMS and box processing."""

import torch
import torch.nn as nn
from torchvision.ops import nms, batched_nms, box_iou


class NMS(nn.Module):
    """Standard Non-Maximum Suppression.

    Args:
        iou_threshold: IoU threshold for suppression
        score_threshold: Minimum score to keep
        max_detections: Maximum detections to keep (per class or total)
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        max_detections: int = 100,
    ):
        super().__init__()
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.max_detections = max_detections

    def forward(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply NMS.

        Args:
            boxes: Boxes (N, 4) in [x1, y1, x2, y2] format
            scores: Confidence scores (N,)

        Returns:
            kept_boxes: Filtered boxes
            kept_scores: Filtered scores
            keep_indices: Indices of kept boxes
        """
        # Filter by score threshold
        mask = scores > self.score_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        indices = torch.where(mask)[0]

        if len(boxes) == 0:
            return boxes, scores, indices

        # Apply NMS
        keep = nms(boxes, scores, self.iou_threshold)

        # Limit detections
        if len(keep) > self.max_detections:
            keep = keep[: self.max_detections]

        return boxes[keep], scores[keep], indices[keep]


class SoftNMS(nn.Module):
    """Soft Non-Maximum Suppression.

    Instead of removing overlapping boxes, reduces their scores.

    Paper: "Soft-NMS -- Improving Object Detection With One Line of Code"
    https://arxiv.org/abs/1704.04503

    Args:
        iou_threshold: IoU threshold for score decay
        score_threshold: Minimum score to keep
        sigma: Gaussian decay parameter
        method: 'linear' or 'gaussian'
        max_detections: Maximum detections to keep
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.001,
        sigma: float = 0.5,
        method: str = "gaussian",
        max_detections: int = 100,
    ):
        super().__init__()
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.sigma = sigma
        self.method = method
        self.max_detections = max_detections

    def forward(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply Soft-NMS.

        Args:
            boxes: Boxes (N, 4) in [x1, y1, x2, y2] format
            scores: Confidence scores (N,)

        Returns:
            kept_boxes: Filtered boxes
            kept_scores: Adjusted scores
            keep_indices: Indices of kept boxes
        """
        if len(boxes) == 0:
            empty = torch.tensor([], device=boxes.device, dtype=torch.long)
            return boxes, scores, empty

        scores = scores.clone()
        indices = torch.arange(len(boxes), device=boxes.device)
        keep = []

        while len(scores) > 0:
            # Find max score
            max_idx = scores.argmax()
            max_box = boxes[max_idx]
            max_score = scores[max_idx]

            if max_score < self.score_threshold:
                break

            keep.append(indices[max_idx].item())

            # Calculate IoU with remaining boxes
            if len(boxes) > 1:
                ious = box_iou(max_box.unsqueeze(0), boxes).squeeze(0)

                if self.method == "linear":
                    # Linear decay
                    decay = torch.where(
                        ious > self.iou_threshold,
                        1 - ious,
                        torch.ones_like(ious),
                    )
                else:  # gaussian
                    # Gaussian decay
                    decay = torch.exp(-(ious ** 2) / self.sigma)

                scores = scores * decay

            # Remove processed box
            mask = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
            mask[max_idx] = False
            boxes = boxes[mask]
            scores = scores[mask]
            indices = indices[mask]

            if len(keep) >= self.max_detections:
                break

        keep = torch.tensor(keep, device=boxes.device, dtype=torch.long)
        return boxes[keep], scores[keep], keep


class BatchedNMS(nn.Module):
    """Batched NMS for multi-class detection.

    Applies NMS separately per class using torchvision's efficient implementation.

    Args:
        iou_threshold: IoU threshold for suppression
        score_threshold: Minimum score to keep
        max_detections: Maximum detections per image
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        max_detections: int = 100,
    ):
        super().__init__()
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.max_detections = max_detections

    def forward(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply batched NMS.

        Args:
            boxes: Boxes (N, 4)
            scores: Scores (N,)
            labels: Class labels (N,)

        Returns:
            kept_boxes, kept_scores, kept_labels, keep_indices
        """
        # Filter by score threshold
        mask = scores > self.score_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]
        indices = torch.where(mask)[0]

        if len(boxes) == 0:
            empty = torch.tensor([], device=boxes.device, dtype=torch.long)
            return (
                boxes,
                scores,
                labels,
                empty,
            )

        # Apply batched NMS (NMS per class)
        keep = batched_nms(boxes, scores, labels, self.iou_threshold)

        # Limit detections
        if len(keep) > self.max_detections:
            keep = keep[: self.max_detections]

        return boxes[keep], scores[keep], labels[keep], indices[keep]


class DIoUNMS(nn.Module):
    """Distance-IoU NMS.

    Uses DIoU instead of IoU for better handling of overlapping boxes.

    Paper: "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression"
    https://arxiv.org/abs/1911.08287

    Args:
        iou_threshold: DIoU threshold for suppression
        score_threshold: Minimum score to keep
        max_detections: Maximum detections to keep
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        max_detections: int = 100,
    ):
        super().__init__()
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.max_detections = max_detections

    def _diou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Calculate DIoU between box sets."""
        # IoU
        iou = box_iou(boxes1, boxes2)

        # Center distance
        center1 = (boxes1[:, :2] + boxes1[:, 2:]) / 2
        center2 = (boxes2[:, :2] + boxes2[:, 2:]) / 2

        center_dist = ((center1[:, None] - center2[None, :]) ** 2).sum(dim=-1)

        # Enclosing box diagonal
        enclose_mins = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
        enclose_maxs = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
        enclose_diag = ((enclose_maxs - enclose_mins) ** 2).sum(dim=-1)

        diou = iou - center_dist / (enclose_diag + 1e-7)
        return diou

    def forward(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply DIoU-NMS."""
        # Filter by score
        mask = scores > self.score_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        indices = torch.where(mask)[0]

        if len(boxes) == 0:
            empty = torch.tensor([], device=boxes.device, dtype=torch.long)
            return boxes, scores, empty

        # Sort by score
        order = scores.argsort(descending=True)
        boxes = boxes[order]
        scores = scores[order]
        indices = indices[order]

        keep = []
        while len(boxes) > 0:
            keep.append(0)

            if len(boxes) == 1:
                break

            # DIoU with remaining boxes
            diou = self._diou(boxes[:1], boxes[1:]).squeeze(0)

            # Keep boxes with DIoU below threshold
            mask = diou < self.iou_threshold
            boxes = boxes[1:][mask]
            scores = scores[1:][mask]
            indices = indices[1:][mask]

            if len(keep) >= self.max_detections:
                break

        keep = torch.tensor(keep, device=boxes.device, dtype=torch.long)
        return boxes[keep], scores[keep], indices[keep]


class MultiClassNMS(nn.Module):
    """Multi-class NMS with class-specific thresholds.

    Args:
        num_classes: Number of classes
        iou_threshold: IoU threshold (single or per-class)
        score_threshold: Score threshold (single or per-class)
        max_detections: Maximum total detections
        class_agnostic: Whether to apply NMS across all classes
    """

    def __init__(
        self,
        num_classes: int,
        iou_threshold: float | list[float] = 0.5,
        score_threshold: float | list[float] = 0.05,
        max_detections: int = 100,
        class_agnostic: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.class_agnostic = class_agnostic
        self.max_detections = max_detections

        # Handle per-class thresholds
        if isinstance(iou_threshold, (int, float)):
            iou_threshold = [iou_threshold] * num_classes
        if isinstance(score_threshold, (int, float)):
            score_threshold = [score_threshold] * num_classes

        self.register_buffer("iou_thresholds", torch.tensor(iou_threshold))
        self.register_buffer("score_thresholds", torch.tensor(score_threshold))

    def forward(
        self,
        boxes: torch.Tensor,
        class_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply multi-class NMS.

        Args:
            boxes: Boxes (N, 4)
            class_scores: Per-class scores (N, num_classes)

        Returns:
            kept_boxes, kept_scores, kept_labels
        """
        device = boxes.device
        all_boxes = []
        all_scores = []
        all_labels = []

        for cls_id in range(self.num_classes):
            scores = class_scores[:, cls_id]
            score_thresh = self.score_thresholds[cls_id].item()
            iou_thresh = self.iou_thresholds[cls_id].item()

            # Filter by score
            mask = scores > score_thresh
            if not mask.any():
                continue

            cls_boxes = boxes[mask]
            cls_scores = scores[mask]

            # Apply NMS
            keep = nms(cls_boxes, cls_scores, iou_thresh)

            all_boxes.append(cls_boxes[keep])
            all_scores.append(cls_scores[keep])
            all_labels.append(torch.full((len(keep),), cls_id, device=device, dtype=torch.long))

        if not all_boxes:
            return (
                torch.empty((0, 4), device=device),
                torch.empty(0, device=device),
                torch.empty(0, device=device, dtype=torch.long),
            )

        boxes = torch.cat(all_boxes)
        scores = torch.cat(all_scores)
        labels = torch.cat(all_labels)

        # Sort by score and limit
        order = scores.argsort(descending=True)
        if len(order) > self.max_detections:
            order = order[: self.max_detections]

        return boxes[order], scores[order], labels[order]


class DetectionPostprocessor(nn.Module):
    """Complete detection postprocessor pipeline.

    Combines score filtering, NMS, and coordinate transforms.

    Args:
        num_classes: Number of classes
        nms_type: Type of NMS ('standard', 'soft', 'diou', 'batched')
        iou_threshold: IoU threshold for NMS
        score_threshold: Minimum score threshold
        max_detections: Maximum detections per image
    """

    def __init__(
        self,
        num_classes: int,
        nms_type: str = "batched",
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        max_detections: int = 100,
    ):
        super().__init__()
        self.num_classes = num_classes

        if nms_type == "standard":
            self.nms = NMS(iou_threshold, score_threshold, max_detections)
        elif nms_type == "soft":
            self.nms = SoftNMS(iou_threshold, score_threshold, max_detections=max_detections)
        elif nms_type == "diou":
            self.nms = DIoUNMS(iou_threshold, score_threshold, max_detections)
        elif nms_type == "batched":
            self.nms = BatchedNMS(iou_threshold, score_threshold, max_detections)
        else:
            raise ValueError(f"Unknown NMS type: {nms_type}")

        self.nms_type = nms_type
        self.score_threshold = score_threshold

    def forward(
        self,
        boxes: torch.Tensor,
        class_scores: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply detection postprocessing.

        Args:
            boxes: Predicted boxes (N, 4)
            class_scores: Class scores (N, num_classes) or (N,) for single class

        Returns:
            Dict with 'boxes', 'scores', 'labels'
        """
        device = boxes.device

        # Handle single-class case
        if class_scores.dim() == 1 or class_scores.shape[1] == 1:
            scores = class_scores.squeeze(-1)
            kept_boxes, kept_scores, _ = self.nms(boxes, scores)
            return {
                "boxes": kept_boxes,
                "scores": kept_scores,
                "labels": torch.zeros(len(kept_boxes), device=device, dtype=torch.long),
            }

        # Multi-class: get best class per box
        scores, labels = class_scores.max(dim=1)

        if self.nms_type == "batched":
            kept_boxes, kept_scores, kept_labels, _ = self.nms(boxes, scores, labels)
        else:
            # Apply NMS per class manually
            all_boxes, all_scores, all_labels = [], [], []
            for cls_id in range(self.num_classes):
                mask = labels == cls_id
                if not mask.any():
                    continue

                cls_boxes = boxes[mask]
                cls_scores = scores[mask]

                if hasattr(self.nms, "forward"):
                    result = self.nms(cls_boxes, cls_scores)
                    kept_b, kept_s = result[0], result[1]
                else:
                    kept_b, kept_s = cls_boxes, cls_scores

                all_boxes.append(kept_b)
                all_scores.append(kept_s)
                all_labels.append(
                    torch.full((len(kept_b),), cls_id, device=device, dtype=torch.long)
                )

            if all_boxes:
                kept_boxes = torch.cat(all_boxes)
                kept_scores = torch.cat(all_scores)
                kept_labels = torch.cat(all_labels)

                # Sort and limit
                order = kept_scores.argsort(descending=True)
                kept_boxes = kept_boxes[order]
                kept_scores = kept_scores[order]
                kept_labels = kept_labels[order]
            else:
                kept_boxes = torch.empty((0, 4), device=device)
                kept_scores = torch.empty(0, device=device)
                kept_labels = torch.empty(0, device=device, dtype=torch.long)

        return {
            "boxes": kept_boxes,
            "scores": kept_scores,
            "labels": kept_labels,
        }

