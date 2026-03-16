"""Classification metrics using TorchMetrics."""

from typing import Literal

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
    MulticlassAUROC,
    MulticlassConfusionMatrix,
    MulticlassCalibrationError,
    BinaryAccuracy,
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score,
    BinaryAUROC,
    BinaryConfusionMatrix,
    MultilabelAccuracy,
    MultilabelPrecision,
    MultilabelRecall,
    MultilabelF1Score,
    MultilabelAUROC,
)


def get_classification_metrics(
    num_classes: int,
    task: Literal["multiclass", "binary", "multilabel"] = "multiclass",
    average: Literal["micro", "macro", "weighted", "none"] = "macro",
    prefix: str = "",
    include_auroc: bool = True,
    include_calibration: bool = False,
) -> MetricCollection:
    """Get standard classification metrics collection.

    Args:
        num_classes: Number of classes
        task: Classification task type
        average: Averaging method for multi-class metrics
        prefix: Prefix for metric names (e.g., 'val/')
        include_auroc: Whether to include AUROC (requires probabilities)
        include_calibration: Whether to include calibration error

    Returns:
        MetricCollection with standard classification metrics
    """
    if task == "binary":
        metrics = {
            "accuracy": BinaryAccuracy(),
            "precision": BinaryPrecision(),
            "recall": BinaryRecall(),
            "f1": BinaryF1Score(),
        }
        if include_auroc:
            metrics["auroc"] = BinaryAUROC()

    elif task == "multilabel":
        metrics = {
            "accuracy": MultilabelAccuracy(num_labels=num_classes, average=average),
            "precision": MultilabelPrecision(num_labels=num_classes, average=average),
            "recall": MultilabelRecall(num_labels=num_classes, average=average),
            "f1": MultilabelF1Score(num_labels=num_classes, average=average),
        }
        if include_auroc:
            metrics["auroc"] = MultilabelAUROC(num_labels=num_classes, average=average)

    else:  # multiclass
        metrics = {
            "accuracy": MulticlassAccuracy(num_classes=num_classes, average=average),
            "precision": MulticlassPrecision(num_classes=num_classes, average=average),
            "recall": MulticlassRecall(num_classes=num_classes, average=average),
            "f1": MulticlassF1Score(num_classes=num_classes, average=average),
        }
        if include_auroc:
            metrics["auroc"] = MulticlassAUROC(num_classes=num_classes, average=average)
        if include_calibration:
            metrics["ece"] = MulticlassCalibrationError(num_classes=num_classes, n_bins=15)

    return MetricCollection(metrics, prefix=prefix)


def get_confusion_matrix_metric(
    num_classes: int,
    task: Literal["multiclass", "binary"] = "multiclass",
    normalize: Literal["true", "pred", "all", "none"] | None = None,
) -> Metric:
    """Get confusion matrix metric.

    Args:
        num_classes: Number of classes
        task: Classification task type
        normalize: Normalization mode

    Returns:
        Confusion matrix metric
    """
    if task == "binary":
        return BinaryConfusionMatrix(normalize=normalize)
    return MulticlassConfusionMatrix(num_classes=num_classes, normalize=normalize)


class TopKAccuracy(Metric):
    """Top-K accuracy metric.

    Computes accuracy considering if the correct class is in the top-k predictions.

    Args:
        k: Number of top predictions to consider
        num_classes: Number of classes
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, k: int = 5, num_classes: int | None = None):
        super().__init__()
        self.k = k
        self.num_classes = num_classes

        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update state with predictions and targets.

        Args:
            preds: Predicted logits or probabilities (N, C)
            target: Ground truth class indices (N,)
        """
        # Get top-k predictions
        _, top_k_preds = preds.topk(self.k, dim=1)

        # Check if target is in top-k
        correct = (top_k_preds == target.unsqueeze(1)).any(dim=1)

        self.correct += correct.sum()
        self.total += target.numel()

    def compute(self) -> torch.Tensor:
        """Compute Top-K accuracy."""
        return self.correct.float() / self.total


class BalancedAccuracy(Metric):
    """Balanced accuracy metric.

    Computes the average of recall for each class, useful for imbalanced datasets.

    Args:
        num_classes: Number of classes
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

        self.add_state(
            "correct_per_class",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total_per_class",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update state with predictions and targets.

        Args:
            preds: Predicted class indices or logits (N,) or (N, C)
            target: Ground truth class indices (N,)
        """
        if preds.dim() > 1:
            preds = preds.argmax(dim=1)

        for cls in range(self.num_classes):
            cls_mask = target == cls
            self.total_per_class[cls] += cls_mask.sum()
            self.correct_per_class[cls] += (preds[cls_mask] == cls).sum()

    def compute(self) -> torch.Tensor:
        """Compute balanced accuracy."""
        # Avoid division by zero
        recall_per_class = self.correct_per_class / (self.total_per_class + 1e-8)

        # Only consider classes that have samples
        valid_classes = self.total_per_class > 0
        if valid_classes.sum() == 0:
            return torch.tensor(0.0)

        return recall_per_class[valid_classes].mean()


class CohenKappa(Metric):
    """Cohen's Kappa coefficient for classification agreement.

    Measures agreement between predictions and ground truth,
    accounting for chance agreement.

    Args:
        num_classes: Number of classes
        weights: Weighting scheme ('linear', 'quadratic', or None)
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(
        self,
        num_classes: int,
        weights: Literal["linear", "quadratic"] | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.weights = weights

        self.add_state(
            "confusion_matrix",
            default=torch.zeros(num_classes, num_classes),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update confusion matrix."""
        if preds.dim() > 1:
            preds = preds.argmax(dim=1)

        for p, t in zip(preds, target):
            self.confusion_matrix[t, p] += 1

    def compute(self) -> torch.Tensor:
        """Compute Cohen's Kappa."""
        n = self.confusion_matrix.sum()
        if n == 0:
            return torch.tensor(0.0)

        # Observed agreement
        po = self.confusion_matrix.diag().sum() / n

        # Expected agreement
        sum_pred = self.confusion_matrix.sum(dim=0)
        sum_true = self.confusion_matrix.sum(dim=1)
        pe = (sum_pred * sum_true).sum() / (n * n)

        # Kappa
        if pe == 1:
            return torch.tensor(1.0)

        kappa = (po - pe) / (1 - pe)

        # Apply weights if specified
        if self.weights is not None:
            weight_matrix = torch.zeros_like(self.confusion_matrix)
            for i in range(self.num_classes):
                for j in range(self.num_classes):
                    if self.weights == "linear":
                        weight_matrix[i, j] = abs(i - j)
                    else:  # quadratic
                        weight_matrix[i, j] = (i - j) ** 2

            # Weighted kappa
            max_weight = weight_matrix.max()
            if max_weight > 0:
                weight_matrix = weight_matrix / max_weight

            observed_weighted = (self.confusion_matrix * weight_matrix).sum() / n
            expected_weighted = (
                torch.outer(sum_true, sum_pred) * weight_matrix
            ).sum() / (n * n)

            if expected_weighted == 1:
                return torch.tensor(1.0)

            kappa = 1 - observed_weighted / expected_weighted

        return kappa

