"""Detection loss functions for object detection."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_toolbelt.losses.registry import LOSSES


# ─────────────────────────────────────────────────────────────
# IoU-based Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("iou_loss")
class IoULoss(nn.Module):
    """IoU Loss for bounding box regression.

    Args:
        reduction: 'mean', 'sum', or 'none'
        eps: Small epsilon for numerical stability
    """

    def __init__(self, reduction: str = "mean", eps: float = 1e-7):
        super().__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted boxes (N, 4) in xyxy format
            target: Target boxes (N, 4) in xyxy format
        """
        iou = self._compute_iou(pred, target)
        loss = 1 - iou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _compute_iou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute IoU between predicted and target boxes."""
        # Intersection
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        # Areas
        pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
        target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])

        # Union
        union = pred_area + target_area - inter_area

        return inter_area / (union + self.eps)


@LOSSES.register("giou_loss")
class GIoULoss(IoULoss):
    """Generalized IoU Loss.

    Paper: https://arxiv.org/abs/1902.09630
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        giou = self._compute_giou(pred, target)
        loss = 1 - giou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _compute_giou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Standard IoU components
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
        target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
        union = pred_area + target_area - inter_area

        iou = inter_area / (union + self.eps)

        # Enclosing box
        enclose_x1 = torch.min(pred[:, 0], target[:, 0])
        enclose_y1 = torch.min(pred[:, 1], target[:, 1])
        enclose_x2 = torch.max(pred[:, 2], target[:, 2])
        enclose_y2 = torch.max(pred[:, 3], target[:, 3])

        enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)

        # GIoU
        giou = iou - (enclose_area - union) / (enclose_area + self.eps)

        return giou


@LOSSES.register("diou_loss")
class DIoULoss(IoULoss):
    """Distance IoU Loss.

    Paper: https://arxiv.org/abs/1911.08287
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diou = self._compute_diou(pred, target)
        loss = 1 - diou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _compute_diou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # IoU components
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
        target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
        union = pred_area + target_area - inter_area

        iou = inter_area / (union + self.eps)

        # Center distance
        pred_center = (pred[:, :2] + pred[:, 2:]) / 2
        target_center = (target[:, :2] + target[:, 2:]) / 2
        center_dist = ((pred_center - target_center) ** 2).sum(dim=-1)

        # Enclosing box diagonal
        enclose_x1 = torch.min(pred[:, 0], target[:, 0])
        enclose_y1 = torch.min(pred[:, 1], target[:, 1])
        enclose_x2 = torch.max(pred[:, 2], target[:, 2])
        enclose_y2 = torch.max(pred[:, 3], target[:, 3])

        enclose_diag = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2

        # DIoU
        diou = iou - center_dist / (enclose_diag + self.eps)

        return diou


@LOSSES.register("ciou_loss")
class CIoULoss(DIoULoss):
    """Complete IoU Loss.

    Paper: https://arxiv.org/abs/1911.08287
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ciou = self._compute_ciou(pred, target)
        loss = 1 - ciou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _compute_ciou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # DIoU components
        diou = self._compute_diou(pred, target)

        # IoU for alpha calculation
        iou = self._compute_iou(pred, target)

        # Aspect ratio consistency
        pred_w = pred[:, 2] - pred[:, 0]
        pred_h = pred[:, 3] - pred[:, 1]
        target_w = target[:, 2] - target[:, 0]
        target_h = target[:, 3] - target[:, 1]

        v = (4 / (math.pi**2)) * (
            torch.atan(target_w / (target_h + self.eps))
            - torch.atan(pred_w / (pred_h + self.eps))
        ) ** 2

        with torch.no_grad():
            alpha = v / (1 - iou + v + self.eps)

        # CIoU
        ciou = diou - alpha * v

        return ciou

    def _compute_iou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
        target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
        union = pred_area + target_area - inter_area

        return inter_area / (union + self.eps)


@LOSSES.register("eiou_loss")
class EIoULoss(CIoULoss):
    """Efficient IoU Loss.

    Paper: https://arxiv.org/abs/2101.08158
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        eiou = self._compute_eiou(pred, target)
        loss = 1 - eiou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _compute_eiou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # IoU
        iou = self._compute_iou(pred, target)

        # Center distance
        pred_center = (pred[:, :2] + pred[:, 2:]) / 2
        target_center = (target[:, :2] + target[:, 2:]) / 2
        center_dist = ((pred_center - target_center) ** 2).sum(dim=-1)

        # Enclosing box
        enclose_x1 = torch.min(pred[:, 0], target[:, 0])
        enclose_y1 = torch.min(pred[:, 1], target[:, 1])
        enclose_x2 = torch.max(pred[:, 2], target[:, 2])
        enclose_y2 = torch.max(pred[:, 3], target[:, 3])

        enclose_diag = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2
        enclose_w = enclose_x2 - enclose_x1
        enclose_h = enclose_y2 - enclose_y1

        # Width and height distances
        pred_w = pred[:, 2] - pred[:, 0]
        pred_h = pred[:, 3] - pred[:, 1]
        target_w = target[:, 2] - target[:, 0]
        target_h = target[:, 3] - target[:, 1]

        rho_w = ((pred_w - target_w) ** 2) / (enclose_w**2 + self.eps)
        rho_h = ((pred_h - target_h) ** 2) / (enclose_h**2 + self.eps)

        # EIoU
        eiou = iou - center_dist / (enclose_diag + self.eps) - rho_w - rho_h

        return eiou


@LOSSES.register("siou_loss")
class SIoULoss(IoULoss):
    """SIoU Loss (SCYLLA-IoU).

    Paper: https://arxiv.org/abs/2205.12740

    Args:
        theta: Threshold for angle cost
    """

    def __init__(self, reduction: str = "mean", eps: float = 1e-7, theta: float = 4.0):
        super().__init__(reduction=reduction, eps=eps)
        self.theta = theta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        siou = self._compute_siou(pred, target)
        loss = 1 - siou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _compute_siou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # IoU
        iou = self._compute_iou(pred, target)

        # Centers
        pred_center = (pred[:, :2] + pred[:, 2:]) / 2
        target_center = (target[:, :2] + target[:, 2:]) / 2

        # Angle cost
        sigma = ((pred_center - target_center) ** 2).sum(dim=-1).sqrt()
        sin_alpha = (pred_center[:, 1] - target_center[:, 1]).abs() / (sigma + self.eps)
        sin_beta = (pred_center[:, 0] - target_center[:, 0]).abs() / (sigma + self.eps)

        sin_alpha = sin_alpha.clamp(min=self.eps, max=1 - self.eps)
        sin_beta = sin_beta.clamp(min=self.eps, max=1 - self.eps)

        threshold = torch.pow(torch.tensor(2.0, device=pred.device), 0.5) / 2
        sin_alpha = torch.where(sin_alpha > threshold, sin_beta, sin_alpha)

        angle_cost = torch.cos(2 * torch.asin(sin_alpha) - math.pi / 2)

        # Distance cost
        pred_w = pred[:, 2] - pred[:, 0]
        pred_h = pred[:, 3] - pred[:, 1]
        target_w = target[:, 2] - target[:, 0]
        target_h = target[:, 3] - target[:, 1]

        rho_x = ((pred_center[:, 0] - target_center[:, 0]) / (target_w + self.eps)) ** 2
        rho_y = ((pred_center[:, 1] - target_center[:, 1]) / (target_h + self.eps)) ** 2

        gamma = 2 - angle_cost
        distance_cost = 2 - torch.exp(-gamma * rho_x) - torch.exp(-gamma * rho_y)

        # Shape cost
        omega_w = (pred_w - target_w).abs() / (torch.max(pred_w, target_w) + self.eps)
        omega_h = (pred_h - target_h).abs() / (torch.max(pred_h, target_h) + self.eps)

        shape_cost = torch.pow(1 - torch.exp(-omega_w), self.theta) + torch.pow(
            1 - torch.exp(-omega_h), self.theta
        )

        # SIoU
        siou = iou - 0.5 * (distance_cost + shape_cost)

        return siou


# ─────────────────────────────────────────────────────────────
# Detection Classification Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("focal_loss_detection")
class FocalLossForDetection(nn.Module):
    """Focal Loss for object detection (handles class imbalance).

    Paper: https://arxiv.org/abs/1708.02002

    Args:
        alpha: Class weight (can be per-class tensor)
        gamma: Focusing parameter
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(
        self,
        alpha: float | torch.Tensor = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predicted logits (N, num_classes)
            targets: Target labels (N,) or one-hot (N, num_classes)
        """
        p = torch.sigmoid(inputs)

        if targets.dim() == 1:
            # Convert to one-hot
            num_classes = inputs.size(-1)
            targets = F.one_hot(targets, num_classes).float()

        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce_loss * ((1 - p_t) ** self.gamma)

        if isinstance(self.alpha, (float, int)):
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        else:
            alpha_t = self.alpha

        loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("quality_focal_loss")
class QualityFocalLoss(nn.Module):
    """Quality Focal Loss for dense object detection.

    Paper: https://arxiv.org/abs/2006.04388 (GFL)

    Args:
        beta: Focusing parameter
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(self, beta: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted classification scores
            target: Soft targets (IoU scores as quality)
            weight: Optional sample weights
        """
        pred_sigmoid = pred.sigmoid()
        scale_factor = pred_sigmoid - target

        loss = F.binary_cross_entropy_with_logits(
            pred, target, reduction="none"
        ) * scale_factor.abs().pow(self.beta)

        if weight is not None:
            loss = loss * weight

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("varifocal_loss")
class VarifocalLoss(nn.Module):
    """Varifocal Loss for dense object detection.

    Paper: https://arxiv.org/abs/2008.13367 (VarifocalNet)

    Args:
        alpha: Weight for positive samples
        gamma: Focusing parameter
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted classification scores
            target: Soft targets (IoU scores as quality)
        """
        pred_sigmoid = pred.sigmoid()
        focal_weight = target * (target > 0.0).float() + self.alpha * (
            pred_sigmoid - target
        ).abs().pow(self.gamma) * (target <= 0.0).float()

        loss = (
            F.binary_cross_entropy_with_logits(pred, target, reduction="none")
            * focal_weight
        )

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Smooth L1 and Variants
# ─────────────────────────────────────────────────────────────


@LOSSES.register("smooth_l1")
class SmoothL1Loss(nn.SmoothL1Loss):
    """Smooth L1 Loss (Huber Loss) for bounding box regression."""

    pass


@LOSSES.register("balanced_l1")
class BalancedL1Loss(nn.Module):
    """Balanced L1 Loss.

    Paper: https://arxiv.org/abs/1904.02701 (Libra R-CNN)

    Args:
        alpha: Increase gradient for samples with large errors
        gamma: Balance gradient contribution
        beta: Smooth L1 threshold
    """

    def __init__(
        self,
        alpha: float = 0.5,
        gamma: float = 1.5,
        beta: float = 1.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (pred - target).abs()

        b = math.e ** (self.gamma / self.alpha) - 1
        loss = torch.where(
            diff < self.beta,
            self.alpha / b * (b * diff + 1) * torch.log(b * diff / self.beta + 1)
            - self.alpha * diff,
            self.gamma * diff + self.gamma / b - self.alpha * self.beta,
        )

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Combined Detection Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("yolo_loss")
class YOLOLoss(nn.Module):
    """Combined YOLO-style loss.

    Args:
        num_classes: Number of object classes
        lambda_coord: Weight for coordinate loss
        lambda_noobj: Weight for no-object confidence loss
        lambda_obj: Weight for object confidence loss
        lambda_cls: Weight for classification loss
    """

    def __init__(
        self,
        num_classes: int,
        lambda_coord: float = 5.0,
        lambda_noobj: float = 0.5,
        lambda_obj: float = 1.0,
        lambda_cls: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls

        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.ciou = CIoULoss(reduction="none")

    def forward(
        self,
        pred_boxes: torch.Tensor,
        pred_obj: torch.Tensor,
        pred_cls: torch.Tensor,
        target_boxes: torch.Tensor,
        target_obj: torch.Tensor,
        target_cls: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Returns dict with individual loss components and total loss.
        """
        # Object mask
        obj_mask = target_obj > 0
        noobj_mask = ~obj_mask

        # Box loss (only for objects)
        if obj_mask.sum() > 0:
            box_loss = self.ciou(pred_boxes[obj_mask], target_boxes[obj_mask]).mean()
        else:
            box_loss = torch.tensor(0.0, device=pred_boxes.device)

        # Objectness loss
        obj_loss = self.bce(pred_obj[obj_mask], target_obj[obj_mask]).mean() if obj_mask.sum() > 0 else torch.tensor(0.0, device=pred_obj.device)
        noobj_loss = self.bce(pred_obj[noobj_mask], target_obj[noobj_mask]).mean() if noobj_mask.sum() > 0 else torch.tensor(0.0, device=pred_obj.device)

        # Classification loss (only for objects)
        if obj_mask.sum() > 0:
            cls_loss = self.bce(pred_cls[obj_mask], target_cls[obj_mask]).mean()
        else:
            cls_loss = torch.tensor(0.0, device=pred_cls.device)

        # Total loss
        total_loss = (
            self.lambda_coord * box_loss
            + self.lambda_obj * obj_loss
            + self.lambda_noobj * noobj_loss
            + self.lambda_cls * cls_loss
        )

        return {
            "loss": total_loss,
            "box_loss": box_loss,
            "obj_loss": obj_loss,
            "noobj_loss": noobj_loss,
            "cls_loss": cls_loss,
        }


@LOSSES.register("fcos_loss")
class FCOSLoss(nn.Module):
    """FCOS (Fully Convolutional One-Stage) Loss.

    Paper: https://arxiv.org/abs/1904.01355

    Args:
        num_classes: Number of object classes
        alpha: Focal loss alpha
        gamma: Focal loss gamma
    """

    def __init__(
        self,
        num_classes: int,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.focal_loss = FocalLossForDetection(alpha=alpha, gamma=gamma)
        self.giou_loss = GIoULoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        pred_cls: torch.Tensor,
        pred_boxes: torch.Tensor,
        pred_centerness: torch.Tensor,
        target_cls: torch.Tensor,
        target_boxes: torch.Tensor,
        target_centerness: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Classification loss
        cls_loss = self.focal_loss(pred_cls, target_cls)

        # Only compute box and centerness loss for positive samples
        pos_mask = target_cls.sum(dim=-1) > 0

        if pos_mask.sum() > 0:
            box_loss = self.giou_loss(pred_boxes[pos_mask], target_boxes[pos_mask])
            centerness_loss = self.bce(
                pred_centerness[pos_mask], target_centerness[pos_mask]
            )
        else:
            box_loss = torch.tensor(0.0, device=pred_boxes.device)
            centerness_loss = torch.tensor(0.0, device=pred_centerness.device)

        total_loss = cls_loss + box_loss + centerness_loss

        return {
            "loss": total_loss,
            "cls_loss": cls_loss,
            "box_loss": box_loss,
            "centerness_loss": centerness_loss,
        }

