"""Postprocessors for oriented object detection."""

import math

import torch
import torch.nn as nn


def box_area_rotated(boxes: torch.Tensor) -> torch.Tensor:
    """Calculate area of rotated boxes.

    Args:
        boxes: Rotated boxes (N, 5) in [cx, cy, w, h, angle] format

    Returns:
        Areas (N,)
    """
    return boxes[:, 2] * boxes[:, 3]


def rotated_box_to_poly(boxes: torch.Tensor) -> torch.Tensor:
    """Convert rotated boxes to polygon format.

    Args:
        boxes: Rotated boxes (N, 5) in [cx, cy, w, h, angle] format
            angle in radians

    Returns:
        Polygons (N, 8) as [x1, y1, x2, y2, x3, y3, x4, y4]
    """
    cx, cy, w, h, angle = boxes.unbind(dim=-1)

    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)

    # Half dimensions
    hw, hh = w / 2, h / 2

    # Corner offsets before rotation
    dx = torch.stack([hw, hw, -hw, -hw], dim=-1)
    dy = torch.stack([hh, -hh, -hh, hh], dim=-1)

    # Rotate corners
    x = cx.unsqueeze(-1) + dx * cos_a.unsqueeze(-1) - dy * sin_a.unsqueeze(-1)
    y = cy.unsqueeze(-1) + dx * sin_a.unsqueeze(-1) + dy * cos_a.unsqueeze(-1)

    # Stack as polygon
    return torch.stack([x[..., 0], y[..., 0], x[..., 1], y[..., 1],
                        x[..., 2], y[..., 2], x[..., 3], y[..., 3]], dim=-1)


def poly_to_rotated_box(polys: torch.Tensor) -> torch.Tensor:
    """Convert polygon to rotated box format.

    Args:
        polys: Polygons (N, 8) as [x1, y1, x2, y2, x3, y3, x4, y4]

    Returns:
        Rotated boxes (N, 5) in [cx, cy, w, h, angle] format
    """
    x = polys[:, 0::2]  # (N, 4)
    y = polys[:, 1::2]  # (N, 4)

    # Center
    cx = x.mean(dim=-1)
    cy = y.mean(dim=-1)

    # Width and height (distance between consecutive corners)
    edge1 = torch.sqrt((x[:, 1] - x[:, 0]) ** 2 + (y[:, 1] - y[:, 0]) ** 2)
    edge2 = torch.sqrt((x[:, 2] - x[:, 1]) ** 2 + (y[:, 2] - y[:, 1]) ** 2)

    w = torch.max(edge1, edge2)
    h = torch.min(edge1, edge2)

    # Angle (from first edge)
    angle = torch.atan2(y[:, 1] - y[:, 0], x[:, 1] - x[:, 0])

    return torch.stack([cx, cy, w, h, angle], dim=-1)


def rotated_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Calculate IoU between rotated boxes using polygon intersection.

    Simplified version using axis-aligned bounding boxes as approximation.
    For exact computation, use specialized libraries.

    Args:
        boxes1: Rotated boxes (N, 5)
        boxes2: Rotated boxes (M, 5)

    Returns:
        IoU matrix (N, M)
    """
    # Convert to polygons
    poly1 = rotated_box_to_poly(boxes1)
    poly2 = rotated_box_to_poly(boxes2)

    # Get axis-aligned bounds for approximation
    x1_min = poly1[:, 0::2].min(dim=-1).values
    x1_max = poly1[:, 0::2].max(dim=-1).values
    y1_min = poly1[:, 1::2].min(dim=-1).values
    y1_max = poly1[:, 1::2].max(dim=-1).values

    x2_min = poly2[:, 0::2].min(dim=-1).values
    x2_max = poly2[:, 0::2].max(dim=-1).values
    y2_min = poly2[:, 1::2].min(dim=-1).values
    y2_max = poly2[:, 1::2].max(dim=-1).values

    # Intersection
    inter_x1 = torch.max(x1_min[:, None], x2_min[None, :])
    inter_y1 = torch.max(y1_min[:, None], y2_min[None, :])
    inter_x2 = torch.min(x1_max[:, None], x2_max[None, :])
    inter_y2 = torch.min(y1_max[:, None], y2_max[None, :])

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Areas
    area1 = box_area_rotated(boxes1)
    area2 = box_area_rotated(boxes2)

    # Union
    union = area1[:, None] + area2[None, :] - inter_area

    return inter_area / (union + 1e-7)


class RotatedNMS(nn.Module):
    """Non-Maximum Suppression for rotated boxes.

    Args:
        iou_threshold: IoU threshold for suppression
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

    def forward(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply rotated NMS.

        Args:
            boxes: Rotated boxes (N, 5) in [cx, cy, w, h, angle] format
            scores: Confidence scores (N,)

        Returns:
            kept_boxes, kept_scores, keep_indices
        """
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
        remaining = torch.arange(len(boxes), device=boxes.device)

        while len(remaining) > 0:
            # Keep highest scoring box
            keep.append(remaining[0].item())

            if len(remaining) == 1:
                break

            # IoU with remaining boxes
            ious = rotated_iou(
                boxes[remaining[0:1]],
                boxes[remaining[1:]],
            ).squeeze(0)

            # Remove overlapping boxes
            mask = ious < self.iou_threshold
            remaining = remaining[1:][mask]

            if len(keep) >= self.max_detections:
                break

        keep = torch.tensor(keep, device=boxes.device, dtype=torch.long)
        return boxes[keep], scores[keep], indices[keep]


class PolyNMS(nn.Module):
    """NMS for polygon-format boxes.

    Args:
        iou_threshold: IoU threshold for suppression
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
        self.rotated_nms = RotatedNMS(iou_threshold, score_threshold, max_detections)

    def forward(
        self,
        polys: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply polygon NMS.

        Args:
            polys: Polygons (N, 8) as [x1, y1, x2, y2, x3, y3, x4, y4]
            scores: Confidence scores (N,)

        Returns:
            kept_polys, kept_scores, keep_indices
        """
        # Convert to rotated format
        boxes = poly_to_rotated_box(polys)

        # Apply rotated NMS
        kept_boxes, kept_scores, keep_indices = self.rotated_nms(boxes, scores)

        # Convert back to polygon format
        kept_polys = rotated_box_to_poly(kept_boxes)

        return kept_polys, kept_scores, keep_indices


class OrientedDetectionPostprocessor(nn.Module):
    """Complete oriented detection postprocessor.

    Args:
        num_classes: Number of classes
        iou_threshold: IoU threshold for NMS
        score_threshold: Minimum score threshold
        max_detections: Maximum detections per image
        box_format: Input box format ('rotated' or 'poly')
    """

    def __init__(
        self,
        num_classes: int,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        max_detections: int = 100,
        box_format: str = "rotated",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.box_format = box_format

        if box_format == "rotated":
            self.nms = RotatedNMS(iou_threshold, score_threshold, max_detections)
        else:
            self.nms = PolyNMS(iou_threshold, score_threshold, max_detections)

    def forward(
        self,
        boxes: torch.Tensor,
        class_scores: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply oriented detection postprocessing.

        Args:
            boxes: Rotated boxes (N, 5) or polygons (N, 8)
            class_scores: Class scores (N, num_classes)

        Returns:
            Dict with 'boxes', 'scores', 'labels'
        """
        device = boxes.device

        # Get best class per box
        scores, labels = class_scores.max(dim=1)

        all_boxes, all_scores, all_labels = [], [], []

        for cls_id in range(self.num_classes):
            mask = labels == cls_id
            if not mask.any():
                continue

            cls_boxes = boxes[mask]
            cls_scores = scores[mask]

            kept_boxes, kept_scores, _ = self.nms(cls_boxes, cls_scores)

            all_boxes.append(kept_boxes)
            all_scores.append(kept_scores)
            all_labels.append(
                torch.full((len(kept_boxes),), cls_id, device=device, dtype=torch.long)
            )

        if all_boxes:
            boxes = torch.cat(all_boxes)
            scores = torch.cat(all_scores)
            labels = torch.cat(all_labels)

            # Sort by score
            order = scores.argsort(descending=True)
            boxes = boxes[order]
            scores = scores[order]
            labels = labels[order]
        else:
            box_dim = 5 if self.box_format == "rotated" else 8
            boxes = torch.empty((0, box_dim), device=device)
            scores = torch.empty(0, device=device)
            labels = torch.empty(0, device=device, dtype=torch.long)

        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
        }

