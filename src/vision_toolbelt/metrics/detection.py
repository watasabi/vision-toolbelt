"""Detection metrics using TorchMetrics."""

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.detection import MeanAveragePrecision as TorchMeanAveragePrecision


def get_detection_metrics(
    iou_thresholds: list[float] | None = None,
    class_metrics: bool = False,
    prefix: str = "",
) -> MetricCollection:
    """Get standard detection metrics collection.

    Args:
        iou_thresholds: IoU thresholds for mAP (default COCO: 0.5:0.95)
        class_metrics: Whether to compute per-class metrics
        prefix: Prefix for metric names

    Returns:
        MetricCollection with detection metrics
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    metrics = {
        "map": TorchMeanAveragePrecision(
            iou_thresholds=iou_thresholds,
            class_metrics=class_metrics,
        ),
    }

    return MetricCollection(metrics, prefix=prefix)


class IoU(Metric):
    """Intersection over Union metric.

    Computes IoU between predicted and ground truth boxes.

    Args:
        box_format: Format of boxes ('xyxy', 'xywh', 'cxcywh')
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, box_format: str = "xyxy"):
        super().__init__()
        self.box_format = box_format

        self.add_state("iou_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predicted and target boxes.

        Args:
            preds: Predicted boxes (N, 4)
            targets: Target boxes (N, 4)
        """
        if len(preds) == 0 or len(targets) == 0:
            return

        # Convert to xyxy if needed
        preds = self._to_xyxy(preds)
        targets = self._to_xyxy(targets)

        # Compute IoU
        iou = self._compute_iou(preds, targets)

        self.iou_sum += iou.sum()
        self.count += len(iou)

    def compute(self) -> torch.Tensor:
        """Compute mean IoU."""
        return self.iou_sum / (self.count + 1e-8)

    def _to_xyxy(self, boxes: torch.Tensor) -> torch.Tensor:
        """Convert boxes to xyxy format."""
        if self.box_format == "xyxy":
            return boxes
        elif self.box_format == "xywh":
            x, y, w, h = boxes.unbind(-1)
            return torch.stack([x, y, x + w, y + h], dim=-1)
        elif self.box_format == "cxcywh":
            cx, cy, w, h = boxes.unbind(-1)
            return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
        else:
            raise ValueError(f"Unknown box format: {self.box_format}")

    def _compute_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Compute pairwise IoU."""
        # Intersection
        inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        # Areas
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

        # Union
        union = area1 + area2 - inter_area

        return inter_area / (union + 1e-8)


class GIoU(IoU):
    """Generalized IoU metric.

    Paper: "Generalized Intersection over Union"
    https://arxiv.org/abs/1902.09630
    """

    def _compute_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Compute GIoU."""
        # Standard IoU components
        inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1 + area2 - inter_area

        iou = inter_area / (union + 1e-8)

        # Enclosing box
        enclose_x1 = torch.min(boxes1[:, 0], boxes2[:, 0])
        enclose_y1 = torch.min(boxes1[:, 1], boxes2[:, 1])
        enclose_x2 = torch.max(boxes1[:, 2], boxes2[:, 2])
        enclose_y2 = torch.max(boxes1[:, 3], boxes2[:, 3])

        enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)

        # GIoU
        giou = iou - (enclose_area - union) / (enclose_area + 1e-8)

        return giou


class DIoU(IoU):
    """Distance IoU metric.

    Paper: "Distance-IoU Loss"
    https://arxiv.org/abs/1911.08287
    """

    def _compute_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Compute DIoU."""
        # Standard IoU components
        inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1 + area2 - inter_area

        iou = inter_area / (union + 1e-8)

        # Center distance
        center1 = (boxes1[:, :2] + boxes1[:, 2:]) / 2
        center2 = (boxes2[:, :2] + boxes2[:, 2:]) / 2
        center_dist = ((center1 - center2) ** 2).sum(dim=-1)

        # Enclosing box diagonal
        enclose_x1 = torch.min(boxes1[:, 0], boxes2[:, 0])
        enclose_y1 = torch.min(boxes1[:, 1], boxes2[:, 1])
        enclose_x2 = torch.max(boxes1[:, 2], boxes2[:, 2])
        enclose_y2 = torch.max(boxes1[:, 3], boxes2[:, 3])

        enclose_diag = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2

        # DIoU
        diou = iou - center_dist / (enclose_diag + 1e-8)

        return diou


class CIoU(DIoU):
    """Complete IoU metric.

    Paper: "Distance-IoU Loss"
    https://arxiv.org/abs/1911.08287
    """

    def _compute_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Compute CIoU."""
        import math

        # DIoU components
        diou = super()._compute_iou(boxes1, boxes2)

        # Aspect ratio consistency
        w1 = boxes1[:, 2] - boxes1[:, 0]
        h1 = boxes1[:, 3] - boxes1[:, 1]
        w2 = boxes2[:, 2] - boxes2[:, 0]
        h2 = boxes2[:, 3] - boxes2[:, 1]

        v = (4 / (math.pi**2)) * (torch.atan(w1 / (h1 + 1e-8)) - torch.atan(w2 / (h2 + 1e-8))) ** 2

        # IoU for alpha calculation
        inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])
        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - inter_area
        iou = inter_area / (union + 1e-8)

        alpha = v / (1 - iou + v + 1e-8)

        # CIoU
        ciou = diou - alpha * v

        return ciou


class DetectionMetrics(Metric):
    """Comprehensive detection metrics.

    Computes mAP at various IoU thresholds.

    Args:
        num_classes: Number of object classes
        iou_thresholds: IoU thresholds for evaluation
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(
        self,
        num_classes: int,
        iou_thresholds: list[float] = [0.5, 0.75],
    ):
        super().__init__()
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds

        # Store predictions and targets
        self.add_state("predictions", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(
        self,
        pred_boxes: torch.Tensor,
        pred_scores: torch.Tensor,
        pred_labels: torch.Tensor,
        target_boxes: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> None:
        """Update with predictions and targets for one image.

        Args:
            pred_boxes: Predicted boxes (N, 4)
            pred_scores: Prediction scores (N,)
            pred_labels: Predicted class labels (N,)
            target_boxes: Ground truth boxes (M, 4)
            target_labels: Ground truth labels (M,)
        """
        self.predictions.append({
            "boxes": pred_boxes,
            "scores": pred_scores,
            "labels": pred_labels,
        })
        self.targets.append({
            "boxes": target_boxes,
            "labels": target_labels,
        })

    def compute(self) -> dict[str, torch.Tensor]:
        """Compute mAP at different IoU thresholds."""
        results = {}

        for iou_thresh in self.iou_thresholds:
            ap_per_class = []

            for cls in range(self.num_classes):
                ap = self._compute_ap_for_class(cls, iou_thresh)
                ap_per_class.append(ap)

            ap_tensor = torch.tensor(ap_per_class)
            results[f"mAP@{iou_thresh}"] = ap_tensor.mean()

        # Average mAP across thresholds
        results["mAP"] = torch.tensor([results[f"mAP@{t}"] for t in self.iou_thresholds]).mean()

        return results

    def _compute_ap_for_class(self, cls: int, iou_threshold: float) -> float:
        """Compute AP for a single class at given IoU threshold."""
        # Collect all predictions and targets for this class
        all_scores = []
        all_tp = []
        num_gt = 0

        for pred, target in zip(self.predictions, self.targets):
            # Filter by class
            pred_mask = pred["labels"] == cls
            target_mask = target["labels"] == cls

            pred_boxes = pred["boxes"][pred_mask]
            pred_scores = pred["scores"][pred_mask]
            target_boxes = target["boxes"][target_mask]

            num_gt += len(target_boxes)

            if len(pred_boxes) == 0:
                continue

            if len(target_boxes) == 0:
                all_scores.extend(pred_scores.tolist())
                all_tp.extend([0] * len(pred_scores))
                continue

            # Compute IoU matrix
            iou_matrix = self._box_iou(pred_boxes, target_boxes)

            # Match predictions to targets
            matched_targets = set()
            for i in range(len(pred_boxes)):
                all_scores.append(pred_scores[i].item())

                # Find best matching target
                ious = iou_matrix[i]
                best_iou, best_idx = ious.max(dim=0)

                if best_iou >= iou_threshold and best_idx.item() not in matched_targets:
                    all_tp.append(1)
                    matched_targets.add(best_idx.item())
                else:
                    all_tp.append(0)

        if num_gt == 0:
            return 0.0

        # Sort by score
        sorted_indices = sorted(range(len(all_scores)), key=lambda x: all_scores[x], reverse=True)
        sorted_tp = [all_tp[i] for i in sorted_indices]

        # Compute precision-recall curve
        tp_cumsum = torch.tensor(sorted_tp).cumsum(dim=0).float()
        fp_cumsum = torch.arange(1, len(sorted_tp) + 1).float() - tp_cumsum

        precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
        recall = tp_cumsum / num_gt

        # Compute AP using 11-point interpolation
        ap = 0.0
        for t in torch.linspace(0, 1, 11):
            mask = recall >= t
            if mask.any():
                ap += precision[mask].max().item() / 11

        return ap

    def _box_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Compute IoU between two sets of boxes."""
        N, M = len(boxes1), len(boxes2)

        # Expand dimensions for broadcasting
        boxes1 = boxes1.unsqueeze(1).expand(N, M, 4)
        boxes2 = boxes2.unsqueeze(0).expand(N, M, 4)

        # Intersection
        inter_x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
        inter_y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
        inter_x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
        inter_y2 = torch.min(boxes1[..., 3], boxes2[..., 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        # Areas
        area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
        area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])

        # Union
        union = area1 + area2 - inter_area

        return inter_area / (union + 1e-8)

