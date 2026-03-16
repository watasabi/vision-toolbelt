"""Segmentation metrics using TorchMetrics."""

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.segmentation import MeanIoU as TorchMeanIoU


def get_segmentation_metrics(
    num_classes: int,
    prefix: str = "",
    include_background: bool = True,
) -> MetricCollection:
    """Get standard segmentation metrics collection.

    Args:
        num_classes: Number of segmentation classes
        prefix: Prefix for metric names
        include_background: Whether to include background class in metrics

    Returns:
        MetricCollection with segmentation metrics
    """
    metrics = {
        "miou": MeanIoU(num_classes=num_classes, include_background=include_background),
        "dice": DiceScore(num_classes=num_classes, include_background=include_background),
        "pixel_acc": PixelAccuracy(num_classes=num_classes),
    }

    return MetricCollection(metrics, prefix=prefix)


class MeanIoU(Metric):
    """Mean Intersection over Union for semantic segmentation.

    Args:
        num_classes: Number of classes
        include_background: Whether to include background (class 0)
        ignore_index: Index to ignore in computation
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(
        self,
        num_classes: int,
        include_background: bool = True,
        ignore_index: int | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.ignore_index = ignore_index

        self.add_state(
            "intersection",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "union",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predictions and targets.

        Args:
            preds: Predicted segmentation masks (N, H, W) or (N, C, H, W)
            targets: Ground truth masks (N, H, W)
        """
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        # Flatten
        preds = preds.view(-1)
        targets = targets.view(-1)

        # Ignore index
        if self.ignore_index is not None:
            valid = targets != self.ignore_index
            preds = preds[valid]
            targets = targets[valid]

        # Compute per-class intersection and union
        for cls in range(self.num_classes):
            pred_cls = preds == cls
            target_cls = targets == cls

            intersection = (pred_cls & target_cls).sum()
            union = (pred_cls | target_cls).sum()

            self.intersection[cls] += intersection
            self.union[cls] += union

    def compute(self) -> torch.Tensor:
        """Compute mean IoU."""
        iou = self.intersection / (self.union + 1e-8)

        if not self.include_background:
            iou = iou[1:]

        # Only average over classes that have samples
        valid_classes = self.union > 0
        if not self.include_background:
            valid_classes = valid_classes[1:]

        if valid_classes.sum() == 0:
            return torch.tensor(0.0)

        return iou[valid_classes].mean()


class DiceScore(Metric):
    """Dice score (F1) for segmentation.

    Args:
        num_classes: Number of classes
        include_background: Whether to include background class
        smooth: Smoothing factor to avoid division by zero
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(
        self,
        num_classes: int,
        include_background: bool = True,
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.smooth = smooth

        self.add_state(
            "intersection",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "pred_area",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "target_area",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predictions and targets."""
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        preds = preds.view(-1)
        targets = targets.view(-1)

        for cls in range(self.num_classes):
            pred_cls = preds == cls
            target_cls = targets == cls

            self.intersection[cls] += (pred_cls & target_cls).sum()
            self.pred_area[cls] += pred_cls.sum()
            self.target_area[cls] += target_cls.sum()

    def compute(self) -> torch.Tensor:
        """Compute mean Dice score."""
        dice = (2 * self.intersection + self.smooth) / (
            self.pred_area + self.target_area + self.smooth
        )

        if not self.include_background:
            dice = dice[1:]

        return dice.mean()


class PixelAccuracy(Metric):
    """Pixel-wise accuracy for segmentation.

    Args:
        num_classes: Number of classes
        ignore_index: Index to ignore
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, num_classes: int, ignore_index: int | None = None):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predictions and targets."""
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        preds = preds.view(-1)
        targets = targets.view(-1)

        if self.ignore_index is not None:
            valid = targets != self.ignore_index
            preds = preds[valid]
            targets = targets[valid]

        self.correct += (preds == targets).sum()
        self.total += targets.numel()

    def compute(self) -> torch.Tensor:
        """Compute pixel accuracy."""
        return self.correct.float() / (self.total + 1e-8)


class MeanPixelAccuracy(Metric):
    """Mean pixel accuracy per class.

    Args:
        num_classes: Number of classes
        include_background: Whether to include background
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, num_classes: int, include_background: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background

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

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predictions and targets."""
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        preds = preds.view(-1)
        targets = targets.view(-1)

        for cls in range(self.num_classes):
            target_cls = targets == cls
            self.total_per_class[cls] += target_cls.sum()
            self.correct_per_class[cls] += (preds[target_cls] == cls).sum()

    def compute(self) -> torch.Tensor:
        """Compute mean pixel accuracy."""
        acc = self.correct_per_class / (self.total_per_class + 1e-8)

        if not self.include_background:
            acc = acc[1:]

        valid_classes = self.total_per_class > 0
        if not self.include_background:
            valid_classes = valid_classes[1:]

        if valid_classes.sum() == 0:
            return torch.tensor(0.0)

        return acc[valid_classes].mean()


class FrequencyWeightedIoU(Metric):
    """Frequency-weighted IoU for segmentation.

    Weights IoU by class frequency.

    Args:
        num_classes: Number of classes
        include_background: Whether to include background
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, num_classes: int, include_background: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background

        self.add_state(
            "intersection",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "union",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "frequency",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state("total_pixels", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predictions and targets."""
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        preds = preds.view(-1)
        targets = targets.view(-1)

        self.total_pixels += targets.numel()

        for cls in range(self.num_classes):
            pred_cls = preds == cls
            target_cls = targets == cls

            self.intersection[cls] += (pred_cls & target_cls).sum()
            self.union[cls] += (pred_cls | target_cls).sum()
            self.frequency[cls] += target_cls.sum()

    def compute(self) -> torch.Tensor:
        """Compute frequency-weighted IoU."""
        iou = self.intersection / (self.union + 1e-8)
        weights = self.frequency / (self.total_pixels + 1e-8)

        if not self.include_background:
            iou = iou[1:]
            weights = weights[1:]

        return (iou * weights).sum()


class BoundaryIoU(Metric):
    """Boundary IoU for segmentation quality.

    Measures IoU on boundary regions, emphasizing edge accuracy.

    Args:
        num_classes: Number of classes
        dilation: Boundary dilation in pixels
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, num_classes: int, dilation: int = 2):
        super().__init__()
        self.num_classes = num_classes
        self.dilation = dilation

        self.add_state(
            "boundary_intersection",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "boundary_union",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )

    def _get_boundary(self, mask: torch.Tensor) -> torch.Tensor:
        """Extract boundary from binary mask using morphological operations."""
        import torch.nn.functional as F

        # Ensure 4D input for pooling
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0).float()
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1).float()

        # Dilate
        kernel_size = 2 * self.dilation + 1
        dilated = F.max_pool2d(
            mask, kernel_size, stride=1, padding=self.dilation
        )

        # Erode (via dilation of inverted mask)
        eroded = 1 - F.max_pool2d(
            1 - mask, kernel_size, stride=1, padding=self.dilation
        )

        # Boundary = dilated - eroded
        boundary = (dilated - eroded).squeeze()

        return boundary > 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Update with predictions and targets."""
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        batch_size = preds.shape[0]

        for b in range(batch_size):
            for cls in range(self.num_classes):
                pred_cls = (preds[b] == cls).float()
                target_cls = (targets[b] == cls).float()

                pred_boundary = self._get_boundary(pred_cls)
                target_boundary = self._get_boundary(target_cls)

                intersection = (pred_boundary & target_boundary).sum()
                union = (pred_boundary | target_boundary).sum()

                self.boundary_intersection[cls] += intersection
                self.boundary_union[cls] += union

    def compute(self) -> torch.Tensor:
        """Compute mean boundary IoU."""
        biou = self.boundary_intersection / (self.boundary_union + 1e-8)

        valid_classes = self.boundary_union > 0
        if valid_classes.sum() == 0:
            return torch.tensor(0.0)

        return biou[valid_classes].mean()


class PanopticQuality(Metric):
    """Panoptic Quality metric for panoptic segmentation.

    PQ = SQ * RQ, where:
    - SQ (Segmentation Quality) = average IoU of matched segments
    - RQ (Recognition Quality) = F1 of segment matching

    Args:
        num_classes: Number of classes
        stuff_classes: Set of stuff class IDs
        iou_threshold: IoU threshold for matching (default 0.5)
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(
        self,
        num_classes: int,
        stuff_classes: set[int] | None = None,
        iou_threshold: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.stuff_classes = stuff_classes or set()
        self.iou_threshold = iou_threshold

        self.add_state(
            "iou_sum",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "tp",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "fp",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "fn",
            default=torch.zeros(num_classes),
            dist_reduce_fx="sum",
        )

    def update(
        self,
        pred_segments: torch.Tensor,
        pred_labels: torch.Tensor,
        target_segments: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> None:
        """Update with panoptic predictions and targets.

        Args:
            pred_segments: Predicted segment IDs (H, W)
            pred_labels: Predicted class per segment ID
            target_segments: Ground truth segment IDs (H, W)
            target_labels: Ground truth class per segment ID
        """
        # Get unique segments
        pred_ids = pred_segments.unique()
        target_ids = target_segments.unique()

        matched_targets = set()

        for pred_id in pred_ids:
            if pred_id == 0:  # Skip void
                continue

            pred_mask = pred_segments == pred_id
            pred_class = pred_labels[pred_id].item()

            best_iou = 0
            best_target_id = None

            for target_id in target_ids:
                if target_id == 0:
                    continue

                target_mask = target_segments == target_id
                target_class = target_labels[target_id].item()

                if pred_class != target_class:
                    continue

                # Compute IoU
                intersection = (pred_mask & target_mask).sum().float()
                union = (pred_mask | target_mask).sum().float()
                iou = intersection / (union + 1e-8)

                if iou > best_iou:
                    best_iou = iou
                    best_target_id = target_id

            if best_iou >= self.iou_threshold and best_target_id not in matched_targets:
                # True positive
                self.tp[pred_class] += 1
                self.iou_sum[pred_class] += best_iou
                matched_targets.add(best_target_id)
            else:
                # False positive
                self.fp[pred_class] += 1

        # Count false negatives
        for target_id in target_ids:
            if target_id == 0:
                continue
            if target_id not in matched_targets:
                target_class = target_labels[target_id].item()
                self.fn[target_class] += 1

    def compute(self) -> dict[str, torch.Tensor]:
        """Compute PQ, SQ, and RQ."""
        # Segmentation Quality
        sq = self.iou_sum / (self.tp + 1e-8)

        # Recognition Quality (F1)
        rq = self.tp / (self.tp + 0.5 * self.fp + 0.5 * self.fn + 1e-8)

        # Panoptic Quality
        pq = sq * rq

        # Compute averages
        valid_classes = self.tp + self.fn > 0

        results = {
            "pq": pq[valid_classes].mean() if valid_classes.any() else torch.tensor(0.0),
            "sq": sq[valid_classes].mean() if valid_classes.any() else torch.tensor(0.0),
            "rq": rq[valid_classes].mean() if valid_classes.any() else torch.tensor(0.0),
        }

        # Thing vs stuff breakdown
        thing_mask = torch.tensor(
            [i not in self.stuff_classes for i in range(self.num_classes)]
        )
        stuff_mask = ~thing_mask

        if (valid_classes & thing_mask).any():
            results["pq_thing"] = pq[valid_classes & thing_mask].mean()
        if (valid_classes & stuff_mask).any():
            results["pq_stuff"] = pq[valid_classes & stuff_mask].mean()

        return results

