"""Classification loss functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_toolbelt.losses.registry import LOSSES


@LOSSES.register("cross_entropy")
class CrossEntropyLoss(nn.CrossEntropyLoss):
    """Standard CrossEntropyLoss."""

    pass


@LOSSES.register("focal_loss")
class FocalLoss(nn.Module):
    """Focal Loss for imbalanced classification.

    Paper: https://arxiv.org/abs/1708.02002

    Args:
        alpha: Weight for positive class (can be tensor for per-class weights)
        gamma: Focusing parameter (higher = more focus on hard examples)
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(
        self,
        alpha: float | torch.Tensor = 1.0,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


@LOSSES.register("label_smoothing")
class LabelSmoothingLoss(nn.Module):
    """CrossEntropy with Label Smoothing.

    Args:
        smoothing: Label smoothing factor (0.0 = no smoothing)
        num_classes: Number of classes
    """

    def __init__(self, smoothing: float = 0.1, num_classes: int = 1000):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        confidence = 1.0 - self.smoothing
        smooth_value = self.smoothing / (self.num_classes - 1)

        one_hot = torch.full_like(inputs, smooth_value)
        one_hot.scatter_(1, targets.unsqueeze(1), confidence)

        log_probs = F.log_softmax(inputs, dim=1)
        return (-one_hot * log_probs).sum(dim=1).mean()


@LOSSES.register("bce_with_logits")
class BCEWithLogitsLoss(nn.BCEWithLogitsLoss):
    """Binary CrossEntropy with Logits (for multi-label classification)."""

    pass


@LOSSES.register("asymmetric_loss")
class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for Multi-Label Classification.

    Paper: https://arxiv.org/abs/2009.14119

    Args:
        gamma_neg: Focusing parameter for negative samples
        gamma_pos: Focusing parameter for positive samples
        clip: Probability shift for negative samples
        disable_torch_grad_focal_loss: Disable gradient for focal term
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        disable_torch_grad_focal_loss: bool = True,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Positive and negative probabilities
        x_sigmoid = torch.sigmoid(inputs)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # Asymmetric clipping
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # Basic BCE
        los_pos = targets * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=1e-8))
        loss = los_pos + los_neg

        # Asymmetric focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.sum() / inputs.size(0)


@LOSSES.register("poly_loss")
class PolyLoss(nn.Module):
    """PolyLoss: A Polynomial Expansion Perspective of Classification Loss.

    Paper: https://arxiv.org/abs/2204.12511

    Args:
        epsilon: Polynomial coefficient
        softmax: Apply softmax to inputs
    """

    def __init__(self, epsilon: float = 1.0, softmax: bool = True):
        super().__init__()
        self.epsilon = epsilon
        self.softmax = softmax

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.softmax:
            probs = F.softmax(inputs, dim=1)
        else:
            probs = inputs

        # Get probabilities for target classes
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # PolyLoss = CE + epsilon * (1 - pt)
        ce = F.cross_entropy(inputs, targets, reduction="none")
        poly = ce + self.epsilon * (1 - pt)

        return poly.mean()


@LOSSES.register("class_balanced_ce")
class ClassBalancedCrossEntropyLoss(nn.Module):
    """Class-Balanced Cross Entropy Loss.

    Paper: https://arxiv.org/abs/1901.05555

    Args:
        samples_per_class: Number of samples per class
        beta: Hyperparameter (typically 0.9, 0.99, 0.999, or 0.9999)
        gamma: Focal loss gamma (0 for no focal)
    """

    def __init__(
        self,
        samples_per_class: list[int],
        beta: float = 0.9999,
        gamma: float = 0.0,
    ):
        super().__init__()
        self.gamma = gamma

        # Compute effective number of samples
        effective_num = 1.0 - torch.pow(beta, torch.tensor(samples_per_class, dtype=torch.float))
        weights = (1.0 - beta) / effective_num
        weights = weights / weights.sum() * len(samples_per_class)

        self.register_buffer("weights", weights)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weights = self.weights.to(inputs.device)

        if self.gamma > 0:
            # Focal variant
            ce_loss = F.cross_entropy(inputs, targets, weight=weights, reduction="none")
            pt = torch.exp(-ce_loss)
            loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        else:
            loss = F.cross_entropy(inputs, targets, weight=weights)

        return loss


@LOSSES.register("soft_target_ce")
class SoftTargetCrossEntropyLoss(nn.Module):
    """Cross Entropy with Soft Targets (for knowledge distillation).

    Args:
        temperature: Softmax temperature
    """

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits (N, C)
            targets: Soft targets / teacher logits (N, C)
        """
        log_probs = F.log_softmax(inputs / self.temperature, dim=1)
        soft_targets = F.softmax(targets / self.temperature, dim=1)

        loss = -(soft_targets * log_probs).sum(dim=1).mean()
        return loss * (self.temperature ** 2)


@LOSSES.register("kl_divergence")
class KLDivergenceLoss(nn.Module):
    """KL Divergence Loss for distribution matching.

    Args:
        temperature: Softmax temperature
        reduction: 'batchmean', 'sum', or 'none'
    """

    def __init__(self, temperature: float = 1.0, reduction: str = "batchmean"):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs / self.temperature, dim=1)
        targets_probs = F.softmax(targets / self.temperature, dim=1)

        loss = F.kl_div(log_probs, targets_probs, reduction=self.reduction)
        return loss * (self.temperature ** 2)


@LOSSES.register("margin_ranking")
class MarginRankingLoss(nn.MarginRankingLoss):
    """Margin Ranking Loss for pairwise ranking."""

    pass


@LOSSES.register("hinge_embedding")
class HingeEmbeddingLoss(nn.HingeEmbeddingLoss):
    """Hinge Embedding Loss."""

    pass


@LOSSES.register("cosine_embedding")
class CosineEmbeddingLoss(nn.CosineEmbeddingLoss):
    """Cosine Embedding Loss."""

    pass


@LOSSES.register("multi_margin")
class MultiMarginLoss(nn.MultiMarginLoss):
    """Multi-Margin (Multi-Class Hinge) Loss."""

    pass


@LOSSES.register("multi_label_margin")
class MultiLabelMarginLoss(nn.MultiLabelMarginLoss):
    """Multi-Label Margin Loss."""

    pass


@LOSSES.register("multi_label_soft_margin")
class MultiLabelSoftMarginLoss(nn.MultiLabelSoftMarginLoss):
    """Multi-Label Soft Margin Loss."""

    pass


@LOSSES.register("mixup_ce")
class MixupCrossEntropyLoss(nn.Module):
    """Cross Entropy Loss compatible with Mixup/Cutmix augmentation.

    Args:
        reduction: 'mean' or 'sum'
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: torch.Tensor,
        lam: float,
    ) -> torch.Tensor:
        """
        Args:
            inputs: Predicted logits
            targets_a: First target labels
            targets_b: Second target labels (mixed)
            lam: Mixing coefficient
        """
        loss = lam * F.cross_entropy(inputs, targets_a, reduction=self.reduction) + (
            1 - lam
        ) * F.cross_entropy(inputs, targets_b, reduction=self.reduction)
        return loss


@LOSSES.register("seqloss_ce")
class SeqLossCrossEntropy(nn.Module):
    """Sequential Cross Entropy Loss for NLP/sequence tasks.

    Ignores padding tokens.

    Args:
        ignore_index: Index to ignore (padding token)
        label_smoothing: Label smoothing factor
    """

    def __init__(self, ignore_index: int = -100, label_smoothing: float = 0.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (N, L, C) or (N*L, C)
            targets: (N, L) or (N*L,)
        """
        if inputs.dim() == 3:
            # Reshape: (N, L, C) -> (N*L, C)
            inputs = inputs.view(-1, inputs.size(-1))
            targets = targets.view(-1)

        return F.cross_entropy(
            inputs,
            targets,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
