"""Segmentation loss functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_toolbelt.losses.registry import LOSSES


# ─────────────────────────────────────────────────────────────
# Dice-based Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("dice_loss")
class DiceLoss(nn.Module):
    """Dice Loss for segmentation.

    Args:
        smooth: Smoothing factor to avoid division by zero
        reduction: 'mean', 'sum', or 'none'
        from_logits: Whether inputs are logits (apply sigmoid/softmax)
        multiclass: Whether to use softmax for multiclass
    """

    def __init__(
        self,
        smooth: float = 1.0,
        reduction: str = "mean",
        from_logits: bool = True,
        multiclass: bool = False,
    ):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
        self.from_logits = from_logits
        self.multiclass = multiclass

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.from_logits:
            if self.multiclass:
                inputs = F.softmax(inputs, dim=1)
            else:
                inputs = torch.sigmoid(inputs)

        # Flatten
        inputs = inputs.view(inputs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (inputs * targets).sum(dim=1)
        union = inputs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        loss = 1 - dice

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("generalized_dice_loss")
class GeneralizedDiceLoss(nn.Module):
    """Generalized Dice Loss for imbalanced segmentation.

    Paper: https://arxiv.org/abs/1707.03237

    Args:
        smooth: Smoothing factor
        reduction: 'mean', 'sum', or 'none'
        weight_type: 'square' or 'simple' for class weighting
    """

    def __init__(
        self,
        smooth: float = 1e-5,
        reduction: str = "mean",
        weight_type: str = "square",
    ):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
        self.weight_type = weight_type

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (N, C, H, W) logits
            targets: (N, C, H, W) one-hot encoded or (N, H, W) class indices
        """
        num_classes = inputs.size(1)
        inputs = F.softmax(inputs, dim=1)

        # Convert targets to one-hot if needed
        if targets.dim() == 3:
            targets = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

        # Flatten spatial dimensions
        inputs = inputs.view(inputs.size(0), num_classes, -1)
        targets = targets.view(targets.size(0), num_classes, -1)

        # Compute weights based on class frequency
        if self.weight_type == "square":
            weights = 1.0 / (targets.sum(dim=2) ** 2 + self.smooth)
        else:
            weights = 1.0 / (targets.sum(dim=2) + self.smooth)

        # Generalized Dice
        intersection = (inputs * targets).sum(dim=2)
        union = inputs.sum(dim=2) + targets.sum(dim=2)

        weighted_intersection = (weights * intersection).sum(dim=1)
        weighted_union = (weights * union).sum(dim=1)

        gd = (2.0 * weighted_intersection + self.smooth) / (weighted_union + self.smooth)
        loss = 1 - gd

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("tversky_loss")
class TverskyLoss(nn.Module):
    """Tversky Loss for imbalanced segmentation.

    Paper: https://arxiv.org/abs/1706.05721

    Args:
        alpha: Weight for false positives
        beta: Weight for false negatives
        smooth: Smoothing factor
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        inputs = torch.sigmoid(inputs)

        inputs = inputs.view(inputs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        tp = (inputs * targets).sum(dim=1)
        fp = (inputs * (1 - targets)).sum(dim=1)
        fn = ((1 - inputs) * targets).sum(dim=1)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss = 1 - tversky

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("focal_tversky_loss")
class FocalTverskyLoss(TverskyLoss):
    """Focal Tversky Loss.

    Paper: https://arxiv.org/abs/1810.07842

    Args:
        alpha: Weight for false positives
        beta: Weight for false negatives
        gamma: Focusing parameter
    """

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 0.75,
        smooth: float = 1.0,
        reduction: str = "mean",
    ):
        super().__init__(alpha=alpha, beta=beta, smooth=smooth, reduction=reduction)
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        inputs = torch.sigmoid(inputs)

        inputs = inputs.view(inputs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        tp = (inputs * targets).sum(dim=1)
        fp = (inputs * (1 - targets)).sum(dim=1)
        fn = ((1 - inputs) * targets).sum(dim=1)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss = (1 - tversky) ** self.gamma

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Lovász Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("lovasz_hinge")
class LovaszHingeLoss(nn.Module):
    """Lovász-Hinge Loss for binary segmentation.

    Paper: https://arxiv.org/abs/1705.08790

    Args:
        per_image: Compute loss per image then average
    """

    def __init__(self, per_image: bool = True):
        super().__init__()
        self.per_image = per_image

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.per_image:
            losses = []
            for inp, tgt in zip(inputs, targets):
                losses.append(self._lovasz_hinge_flat(inp.view(-1), tgt.view(-1)))
            return torch.stack(losses).mean()
        else:
            return self._lovasz_hinge_flat(inputs.view(-1), targets.view(-1))

    def _lovasz_hinge_flat(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute Lovász hinge loss."""
        if len(labels) == 0:
            return logits.sum() * 0.0

        signs = 2.0 * labels.float() - 1.0
        errors = 1.0 - logits * signs
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        perm = perm.detach()
        gt_sorted = labels[perm]

        grad = self._lovasz_grad(gt_sorted)
        loss = torch.dot(F.relu(errors_sorted), grad)
        return loss

    def _lovasz_grad(self, gt_sorted: torch.Tensor) -> torch.Tensor:
        """Compute gradient of Lovász extension."""
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / union
        if len(jaccard) > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard


@LOSSES.register("lovasz_softmax")
class LovaszSoftmaxLoss(nn.Module):
    """Lovász-Softmax Loss for multiclass segmentation.

    Paper: https://arxiv.org/abs/1705.08790

    Args:
        classes: 'all' for all classes, 'present' for classes present in batch
        per_image: Compute loss per image then average
        ignore_index: Class index to ignore
    """

    def __init__(
        self,
        classes: str = "present",
        per_image: bool = False,
        ignore_index: int | None = None,
    ):
        super().__init__()
        self.classes = classes
        self.per_image = per_image
        self.ignore_index = ignore_index

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (N, C, H, W) logits
            targets: (N, H, W) class indices
        """
        probas = F.softmax(inputs, dim=1)

        if self.per_image:
            losses = []
            for prob, tgt in zip(probas, targets):
                losses.append(self._lovasz_softmax_flat(prob, tgt))
            return torch.stack(losses).mean()
        else:
            return self._lovasz_softmax_flat(probas, targets)

    def _lovasz_softmax_flat(
        self, probas: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute Lovász softmax loss for flattened tensors."""
        C = probas.size(0) if probas.dim() == 3 else probas.size(1)
        losses = []

        # Flatten
        if probas.dim() == 3:
            probas = probas.view(C, -1)
            labels = labels.view(-1)
        else:
            probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
            labels = labels.view(-1)

        # Get classes to compute loss for
        if self.classes == "all":
            classes = range(C)
        else:  # "present"
            classes = labels.unique()
            if self.ignore_index is not None:
                classes = classes[classes != self.ignore_index]

        for c in classes:
            fg = (labels == c).float()
            if fg.sum() == 0:
                continue

            if probas.dim() == 2:
                class_pred = probas[:, c]
            else:
                class_pred = probas[c]

            errors = (fg - class_pred).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]

            grad = self._lovasz_grad(fg_sorted)
            losses.append(torch.dot(errors_sorted, grad))

        if not losses:
            return probas.sum() * 0.0
        return torch.stack(losses).mean()

    def _lovasz_grad(self, gt_sorted: torch.Tensor) -> torch.Tensor:
        """Compute gradient of Lovász extension."""
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / union
        if len(jaccard) > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard


# ─────────────────────────────────────────────────────────────
# Boundary Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("boundary_loss")
class BoundaryLoss(nn.Module):
    """Boundary Loss for segmentation.

    Paper: https://arxiv.org/abs/1812.07032

    Uses distance transform to weight boundary regions.
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        dist_maps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predicted probabilities (after sigmoid)
            dist_maps: Pre-computed distance transform maps
        """
        loss = inputs * dist_maps

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("hausdorff_loss")
class HausdorffDTLoss(nn.Module):
    """Hausdorff Distance Loss using distance transforms.

    Paper: https://arxiv.org/abs/1904.10030

    Args:
        alpha: Weight exponent for distance transform
    """

    def __init__(self, alpha: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        pred_dt: torch.Tensor,
        target_dt: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predicted probabilities
            targets: Ground truth masks
            pred_dt: Distance transform of predictions
            target_dt: Distance transform of targets
        """
        pred_error = (inputs - targets) ** 2
        dist = pred_dt**self.alpha + target_dt**self.alpha

        loss = pred_error * dist

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Combined Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("bce_dice_loss")
class BCEDiceLoss(nn.Module):
    """Combined BCE and Dice Loss.

    Args:
        bce_weight: Weight for BCE component
        dice_weight: Weight for Dice component
        smooth: Dice smoothing factor
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth, from_logits=True)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


@LOSSES.register("ce_dice_loss")
class CEDiceLoss(nn.Module):
    """Combined CrossEntropy and Dice Loss for multiclass.

    Args:
        ce_weight: Weight for CrossEntropy component
        dice_weight: Weight for Dice component
        ignore_index: Index to ignore in CE
    """

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = GeneralizedDiceLoss()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


@LOSSES.register("focal_dice_loss")
class FocalDiceLoss(nn.Module):
    """Combined Focal and Dice Loss.

    Args:
        focal_weight: Weight for Focal Loss component
        dice_weight: Weight for Dice component
        alpha: Focal loss alpha
        gamma: Focal loss gamma
    """

    def __init__(
        self,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

        from vision_toolbelt.losses.classification import FocalLoss
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.dice = DiceLoss()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal_loss = self.focal(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        return self.focal_weight * focal_loss + self.dice_weight * dice_loss


# ─────────────────────────────────────────────────────────────
# Instance Segmentation Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("mask_loss")
class MaskLoss(nn.Module):
    """Mask Loss for instance segmentation (like Mask R-CNN).

    Args:
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        pred_masks: torch.Tensor,
        target_masks: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred_masks: (N, num_classes, H, W) predicted masks
            target_masks: (N, H, W) ground truth masks
            labels: (N,) class labels for each instance
        """
        # Select masks for correct class
        batch_size = pred_masks.size(0)
        indices = torch.arange(batch_size, device=pred_masks.device)
        pred_masks_selected = pred_masks[indices, labels]

        loss = F.binary_cross_entropy_with_logits(
            pred_masks_selected, target_masks.float(), reduction=self.reduction
        )
        return loss


@LOSSES.register("panoptic_loss")
class PanopticLoss(nn.Module):
    """Combined loss for panoptic segmentation.

    Args:
        semantic_weight: Weight for semantic segmentation loss
        instance_weight: Weight for instance segmentation loss
        ignore_index: Index to ignore
    """

    def __init__(
        self,
        semantic_weight: float = 1.0,
        instance_weight: float = 1.0,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.semantic_weight = semantic_weight
        self.instance_weight = instance_weight
        self.semantic_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.instance_loss = DiceLoss()

    def forward(
        self,
        semantic_pred: torch.Tensor,
        semantic_target: torch.Tensor,
        instance_pred: torch.Tensor,
        instance_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        sem_loss = self.semantic_loss(semantic_pred, semantic_target)
        inst_loss = self.instance_loss(instance_pred, instance_target)

        total_loss = self.semantic_weight * sem_loss + self.instance_weight * inst_loss

        return {
            "loss": total_loss,
            "semantic_loss": sem_loss,
            "instance_loss": inst_loss,
        }


# ─────────────────────────────────────────────────────────────
# Auxiliary Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("ohem_ce")
class OHEMCrossEntropyLoss(nn.Module):
    """Online Hard Example Mining CrossEntropy Loss.

    Args:
        ignore_index: Index to ignore
        thresh: Threshold for hard examples
        min_kept: Minimum pixels to keep
    """

    def __init__(
        self,
        ignore_index: int = 255,
        thresh: float = 0.7,
        min_kept: int = 100000,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.thresh = thresh
        self.min_kept = min_kept
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=ignore_index, reduction="none"
        )

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute per-pixel loss
        loss = self.criterion(inputs, targets)

        # Flatten
        loss = loss.view(-1)

        # Find hard examples
        pred = F.softmax(inputs, dim=1)
        pred = pred.argmax(dim=1).view(-1)
        targets_flat = targets.view(-1)

        # Get correctly classified pixels
        correct = (pred == targets_flat) & (targets_flat != self.ignore_index)

        # Get confidence for correct predictions
        confidence = pred.new_zeros(pred.size(), dtype=torch.float)
        confidence[correct] = pred.new_tensor(
            F.softmax(inputs, dim=1)
            .max(dim=1)[0]
            .view(-1)[correct]
            .detach()
        )

        # Sort by confidence (lower = harder)
        sorted_loss, _ = loss.sort(descending=True)

        # Keep at least min_kept or all hard examples
        if sorted_loss.numel() > self.min_kept:
            keep = max(self.min_kept, (confidence < self.thresh).sum())
            sorted_loss = sorted_loss[:keep]

        return sorted_loss.mean()

