"""Keypoint detection and pose estimation metrics."""

import torch
from torchmetrics import Metric, MetricCollection


def get_keypoint_metrics(
    num_keypoints: int,
    prefix: str = "",
    pck_thresholds: list[float] = [0.05, 0.1, 0.2],
) -> MetricCollection:
    """Get standard keypoint metrics collection.

    Args:
        num_keypoints: Number of keypoints
        prefix: Prefix for metric names
        pck_thresholds: Thresholds for PCK metric

    Returns:
        MetricCollection with keypoint metrics
    """
    metrics = {}

    for thresh in pck_thresholds:
        metrics[f"pck@{thresh}"] = PCK(threshold=thresh)

    metrics["mpjpe"] = MPJPE()
    metrics["oks"] = OKS(num_keypoints=num_keypoints)

    return MetricCollection(metrics, prefix=prefix)


class PCK(Metric):
    """Percentage of Correct Keypoints.

    A keypoint is correct if it's within a threshold distance
    from the ground truth, normalized by the reference distance.

    Args:
        threshold: Threshold as fraction of reference distance
        reference: Reference for normalization ('bbox', 'torso', or fixed value)
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, threshold: float = 0.1, reference: str = "bbox"):
        super().__init__()
        self.threshold = threshold
        self.reference = reference

        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        visibility: torch.Tensor | None = None,
        bbox: torch.Tensor | None = None,
    ) -> None:
        """Update with predicted and target keypoints.

        Args:
            preds: Predicted keypoints (N, K, 2) or (N, K, 3)
            targets: Ground truth keypoints (N, K, 2) or (N, K, 3)
            visibility: Visibility flags (N, K), optional
            bbox: Bounding boxes (N, 4) for normalization, optional
        """
        # Extract coordinates
        pred_coords = preds[..., :2]
        target_coords = targets[..., :2]

        # Handle visibility
        if visibility is None:
            if targets.shape[-1] == 3:
                visibility = targets[..., 2] > 0
            else:
                visibility = torch.ones(targets.shape[:-1], dtype=torch.bool, device=targets.device)

        # Compute reference distance
        if self.reference == "bbox" and bbox is not None:
            # Use bbox diagonal as reference
            width = bbox[:, 2] - bbox[:, 0]
            height = bbox[:, 3] - bbox[:, 1]
            ref_dist = torch.sqrt(width**2 + height**2).unsqueeze(1)
        elif self.reference == "torso":
            # Use torso length (typically keypoints 5 and 6, or 11 and 12)
            # This is dataset-specific, using a reasonable default
            ref_dist = torch.norm(target_coords[:, 5] - target_coords[:, 6], dim=-1, keepdim=True)
        else:
            # Fixed reference
            ref_dist = torch.tensor(self.reference, device=preds.device) if isinstance(
                self.reference, (int, float)
            ) else torch.tensor(100.0, device=preds.device)

        # Compute distances
        distances = torch.norm(pred_coords - target_coords, dim=-1)

        # Normalize and check threshold
        normalized_dist = distances / (ref_dist + 1e-8)
        correct = (normalized_dist < self.threshold) & visibility

        self.correct += correct.sum()
        self.total += visibility.sum()

    def compute(self) -> torch.Tensor:
        """Compute PCK."""
        return self.correct.float() / (self.total + 1e-8)


class PCKh(PCK):
    """PCK normalized by head size.

    Common in face/body pose estimation.

    Args:
        threshold: Threshold as fraction of head size
        head_idx: Indices of head keypoints (default: [0, 1] for top/bottom of head)
    """

    def __init__(self, threshold: float = 0.5, head_idx: tuple[int, int] = (0, 1)):
        super().__init__(threshold=threshold, reference="head")
        self.head_idx = head_idx

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        visibility: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """Update with head-normalized PCK."""
        # Compute head size as reference
        head_size = torch.norm(
            targets[:, self.head_idx[0], :2] - targets[:, self.head_idx[1], :2],
            dim=-1,
            keepdim=True,
        )

        # Store original reference and override
        orig_ref = self.reference
        self.reference = head_size.mean().item()

        super().update(preds, targets, visibility)

        self.reference = orig_ref


class MPJPE(Metric):
    """Mean Per Joint Position Error.

    Average Euclidean distance between predicted and ground truth keypoints.
    """

    is_differentiable: bool = False
    higher_is_better: bool = False
    full_state_update: bool = False

    def __init__(self):
        super().__init__()

        self.add_state("error_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ) -> None:
        """Update with predictions and targets.

        Args:
            preds: Predicted keypoints (N, K, 2) or (N, K, 3)
            targets: Ground truth keypoints (N, K, 2) or (N, K, 3)
            visibility: Visibility flags (N, K)
        """
        pred_coords = preds[..., :2]
        target_coords = targets[..., :2]

        if visibility is None:
            if targets.shape[-1] == 3:
                visibility = targets[..., 2] > 0
            else:
                visibility = torch.ones(targets.shape[:-1], dtype=torch.bool, device=targets.device)

        distances = torch.norm(pred_coords - target_coords, dim=-1)

        self.error_sum += (distances * visibility).sum()
        self.count += visibility.sum()

    def compute(self) -> torch.Tensor:
        """Compute MPJPE."""
        return self.error_sum / (self.count + 1e-8)


class PA_MPJPE(Metric):
    """Procrustes-Aligned Mean Per Joint Position Error.

    MPJPE after rigid alignment (translation, rotation, scale).
    """

    is_differentiable: bool = False
    higher_is_better: bool = False
    full_state_update: bool = False

    def __init__(self):
        super().__init__()

        self.add_state("error_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ) -> None:
        """Update with Procrustes-aligned predictions."""
        pred_coords = preds[..., :2]
        target_coords = targets[..., :2]

        if visibility is None:
            if targets.shape[-1] == 3:
                visibility = targets[..., 2] > 0
            else:
                visibility = torch.ones(targets.shape[:-1], dtype=torch.bool, device=targets.device)

        # Process each sample
        for i in range(len(preds)):
            vis = visibility[i]
            if vis.sum() < 2:
                continue

            pred_vis = pred_coords[i, vis]
            target_vis = target_coords[i, vis]

            # Procrustes alignment
            aligned_pred = self._procrustes_align(pred_vis, target_vis)

            # Compute error
            distances = torch.norm(aligned_pred - target_vis, dim=-1)
            self.error_sum += distances.sum()
            self.count += len(distances)

    def _procrustes_align(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Align prediction to target using Procrustes analysis."""
        # Center both
        pred_mean = pred.mean(dim=0)
        target_mean = target.mean(dim=0)

        pred_centered = pred - pred_mean
        target_centered = target - target_mean

        # Scale
        pred_scale = torch.norm(pred_centered)
        target_scale = torch.norm(target_centered)

        pred_normalized = pred_centered / (pred_scale + 1e-8)
        target_normalized = target_centered / (target_scale + 1e-8)

        # Rotation (SVD)
        H = pred_normalized.T @ target_normalized
        U, _, Vt = torch.linalg.svd(H)
        R = Vt.T @ U.T

        # Handle reflection
        if torch.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # Apply transformation
        aligned = pred_normalized @ R * target_scale + target_mean

        return aligned

    def compute(self) -> torch.Tensor:
        """Compute PA-MPJPE."""
        return self.error_sum / (self.count + 1e-8)


class OKS(Metric):
    """Object Keypoint Similarity (COCO-style).

    Args:
        num_keypoints: Number of keypoints
        sigmas: Per-keypoint sigmas (default: COCO sigmas if None)
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    # Default COCO sigmas for 17 keypoints
    COCO_SIGMAS = [
        0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
        0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089
    ]

    def __init__(
        self,
        num_keypoints: int,
        sigmas: list[float] | None = None,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints

        if sigmas is None:
            if num_keypoints == 17:
                sigmas = self.COCO_SIGMAS
            else:
                # Default uniform sigmas
                sigmas = [0.05] * num_keypoints

        self.register_buffer("sigmas", torch.tensor(sigmas))

        self.add_state("oks_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        visibility: torch.Tensor | None = None,
        areas: torch.Tensor | None = None,
    ) -> None:
        """Update with predictions and targets.

        Args:
            preds: Predicted keypoints (N, K, 2) or (N, K, 3)
            targets: Ground truth keypoints (N, K, 2) or (N, K, 3)
            visibility: Visibility flags (N, K)
            areas: Object areas for scale normalization (N,)
        """
        pred_coords = preds[..., :2]
        target_coords = targets[..., :2]

        if visibility is None:
            if targets.shape[-1] == 3:
                visibility = targets[..., 2] > 0
            else:
                visibility = torch.ones(targets.shape[:-1], dtype=torch.bool, device=targets.device)

        # Estimate area from keypoints if not provided
        if areas is None:
            # Use bounding box of visible keypoints
            batch_size = targets.shape[0]
            areas = torch.zeros(batch_size, device=targets.device)

            for i in range(batch_size):
                vis = visibility[i]
                if vis.sum() > 0:
                    vis_kpts = target_coords[i, vis]
                    min_xy = vis_kpts.min(dim=0).values
                    max_xy = vis_kpts.max(dim=0).values
                    areas[i] = (max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1])

        # Compute OKS per instance
        for i in range(len(preds)):
            vis = visibility[i]
            if vis.sum() == 0:
                continue

            # Squared distances
            d2 = ((pred_coords[i] - target_coords[i]) ** 2).sum(dim=-1)

            # Variance (2 * sigma^2 * area)
            var = 2 * (self.sigmas.to(d2.device) ** 2) * (areas[i] + 1e-8)

            # OKS per keypoint
            oks_per_kpt = torch.exp(-d2 / (2 * var))

            # Average over visible keypoints
            oks = (oks_per_kpt * vis.float()).sum() / (vis.sum() + 1e-8)

            self.oks_sum += oks
            self.count += 1

    def compute(self) -> torch.Tensor:
        """Compute mean OKS."""
        return self.oks_sum / (self.count + 1e-8)


class AP_OKS(Metric):
    """Average Precision using OKS (COCO-style).

    Args:
        num_keypoints: Number of keypoints
        iou_thresholds: OKS thresholds for AP calculation
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(
        self,
        num_keypoints: int,
        iou_thresholds: list[float] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.iou_thresholds = iou_thresholds
        self.oks_metric = OKS(num_keypoints=num_keypoints)

        self.add_state("predictions", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(
        self,
        pred_keypoints: torch.Tensor,
        pred_scores: torch.Tensor,
        target_keypoints: torch.Tensor,
        target_visibility: torch.Tensor | None = None,
        target_areas: torch.Tensor | None = None,
    ) -> None:
        """Update with predictions and targets for one image."""
        self.predictions.append({
            "keypoints": pred_keypoints,
            "scores": pred_scores,
        })
        self.targets.append({
            "keypoints": target_keypoints,
            "visibility": target_visibility,
            "areas": target_areas,
        })

    def compute(self) -> dict[str, torch.Tensor]:
        """Compute AP at different OKS thresholds."""
        results = {}

        for oks_thresh in self.iou_thresholds:
            ap = self._compute_ap_at_oks(oks_thresh)
            results[f"AP@{oks_thresh}"] = ap

        # Mean AP across thresholds
        results["AP"] = torch.tensor([results[f"AP@{t}"] for t in self.iou_thresholds]).mean()

        return results

    def _compute_ap_at_oks(self, oks_threshold: float) -> float:
        """Compute AP at a specific OKS threshold."""
        all_scores = []
        all_tp = []
        num_gt = 0

        for pred, target in zip(self.predictions, self.targets):
            pred_kpts = pred["keypoints"]
            pred_scores = pred["scores"]
            target_kpts = target["keypoints"]
            target_vis = target["visibility"]
            target_areas = target["areas"]

            num_gt += len(target_kpts)

            if len(pred_kpts) == 0:
                continue

            if len(target_kpts) == 0:
                all_scores.extend(pred_scores.tolist())
                all_tp.extend([0] * len(pred_scores))
                continue

            # Compute OKS matrix
            oks_matrix = self._compute_oks_matrix(
                pred_kpts, target_kpts, target_vis, target_areas
            )

            # Match predictions to targets
            matched_targets = set()
            sorted_idx = pred_scores.argsort(descending=True)

            for idx in sorted_idx:
                all_scores.append(pred_scores[idx].item())

                # Find best matching target
                oks_vals = oks_matrix[idx]
                best_oks, best_target = oks_vals.max(dim=0)

                if best_oks >= oks_threshold and best_target.item() not in matched_targets:
                    all_tp.append(1)
                    matched_targets.add(best_target.item())
                else:
                    all_tp.append(0)

        if num_gt == 0:
            return 0.0

        # Sort by score and compute precision-recall
        sorted_idx = sorted(range(len(all_scores)), key=lambda x: all_scores[x], reverse=True)
        sorted_tp = [all_tp[i] for i in sorted_idx]

        tp_cumsum = torch.tensor(sorted_tp).cumsum(dim=0).float()
        fp_cumsum = torch.arange(1, len(sorted_tp) + 1).float() - tp_cumsum

        precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
        recall = tp_cumsum / num_gt

        # 101-point interpolation (COCO style)
        ap = 0.0
        for t in torch.linspace(0, 1, 101):
            mask = recall >= t
            if mask.any():
                ap += precision[mask].max().item() / 101

        return ap

    def _compute_oks_matrix(
        self,
        pred_kpts: torch.Tensor,
        target_kpts: torch.Tensor,
        target_vis: torch.Tensor | None,
        target_areas: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute OKS between all pairs of predictions and targets."""
        num_preds = len(pred_kpts)
        num_targets = len(target_kpts)

        oks_matrix = torch.zeros(num_preds, num_targets, device=pred_kpts.device)

        for i in range(num_preds):
            for j in range(num_targets):
                self.oks_metric.reset()
                self.oks_metric.update(
                    pred_kpts[i:i+1],
                    target_kpts[j:j+1],
                    target_vis[j:j+1] if target_vis is not None else None,
                    target_areas[j:j+1] if target_areas is not None else None,
                )
                oks_matrix[i, j] = self.oks_metric.compute()

        return oks_matrix


class NME(Metric):
    """Normalized Mean Error for face alignment.

    Common normalizations: inter-ocular, inter-pupil, diagonal.

    Args:
        normalization: Type of normalization
        eye_indices: Indices of eye keypoints for inter-ocular normalization
    """

    is_differentiable: bool = False
    higher_is_better: bool = False
    full_state_update: bool = False

    def __init__(
        self,
        normalization: str = "inter_ocular",
        eye_indices: tuple[int, int] = (36, 45),  # Default for 68-pt landmarks
    ):
        super().__init__()
        self.normalization = normalization
        self.eye_indices = eye_indices

        self.add_state("error_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        bbox: torch.Tensor | None = None,
    ) -> None:
        """Update with predictions and targets.

        Args:
            preds: Predicted landmarks (N, K, 2)
            targets: Ground truth landmarks (N, K, 2)
            bbox: Bounding boxes for diagonal normalization (N, 4)
        """
        # Compute normalization factor
        if self.normalization == "inter_ocular":
            norm = torch.norm(
                targets[:, self.eye_indices[0]] - targets[:, self.eye_indices[1]],
                dim=-1,
            )
        elif self.normalization == "diagonal" and bbox is not None:
            width = bbox[:, 2] - bbox[:, 0]
            height = bbox[:, 3] - bbox[:, 1]
            norm = torch.sqrt(width**2 + height**2)
        else:
            # Use bounding box of landmarks
            min_xy = targets.min(dim=1).values
            max_xy = targets.max(dim=1).values
            width = max_xy[:, 0] - min_xy[:, 0]
            height = max_xy[:, 1] - min_xy[:, 1]
            norm = torch.sqrt(width**2 + height**2)

        # Compute normalized error
        distances = torch.norm(preds - targets, dim=-1).mean(dim=-1)
        nme = distances / (norm + 1e-8)

        self.error_sum += nme.sum()
        self.count += len(nme)

    def compute(self) -> torch.Tensor:
        """Compute NME."""
        return self.error_sum / (self.count + 1e-8)

