"""Keypoint detection and pose estimation loss functions."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_toolbelt.losses.registry import LOSSES


# ─────────────────────────────────────────────────────────────
# Heatmap-based Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("mse_heatmap")
class MSEHeatmapLoss(nn.Module):
    """MSE Loss for heatmap-based keypoint detection.

    Args:
        use_target_weight: Weight loss by keypoint visibility
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(self, use_target_weight: bool = True, reduction: str = "mean"):
        super().__init__()
        self.use_target_weight = use_target_weight
        self.reduction = reduction
        self.criterion = nn.MSELoss(reduction="none")

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted heatmaps (N, K, H, W)
            target: Target heatmaps (N, K, H, W)
            target_weight: Keypoint visibility weights (N, K, 1) or (N, K)
        """
        batch_size = pred.size(0)
        num_joints = pred.size(1)

        # Reshape to (N, K, H*W)
        pred = pred.view(batch_size, num_joints, -1)
        target = target.view(batch_size, num_joints, -1)

        loss = self.criterion(pred, target)

        if self.use_target_weight and target_weight is not None:
            if target_weight.dim() == 2:
                target_weight = target_weight.unsqueeze(-1)
            loss = loss * target_weight

        if self.reduction == "mean":
            if self.use_target_weight and target_weight is not None:
                return loss.sum() / (target_weight.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("adaptive_wing")
class AdaptiveWingLoss(nn.Module):
    """Adaptive Wing Loss for heatmap regression.

    Paper: https://arxiv.org/abs/1904.07399

    Args:
        omega: Hyper-parameter for non-linear part
        theta: Threshold between linear and non-linear
        epsilon: Curvature near zero
        alpha: Weight for adapting different pixels
    """

    def __init__(
        self,
        omega: float = 14.0,
        theta: float = 0.5,
        epsilon: float = 1.0,
        alpha: float = 2.1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        delta = (pred - target).abs()

        # Compute A and C constants
        A = self.omega * (
            1 / (1 + (self.theta / self.epsilon) ** (self.alpha - target))
        ) * (self.alpha - target) * (
            (self.theta / self.epsilon) ** (self.alpha - target - 1)
        ) / self.epsilon
        C = self.theta * A - self.omega * torch.log(
            1 + (self.theta / self.epsilon) ** (self.alpha - target)
        )

        # Compute loss
        loss = torch.where(
            delta < self.theta,
            self.omega
            * torch.log(1 + (delta / self.epsilon) ** (self.alpha - target)),
            A * delta - C,
        )

        if target_weight is not None:
            loss = loss * target_weight

        if self.reduction == "mean":
            if target_weight is not None:
                return loss.sum() / (target_weight.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("wing")
class WingLoss(nn.Module):
    """Wing Loss for facial landmark localization.

    Paper: https://arxiv.org/abs/1711.06753

    Args:
        w: Non-linear region width
        epsilon: Curvature
    """

    def __init__(
        self,
        w: float = 10.0,
        epsilon: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.w = w
        self.epsilon = epsilon
        self.reduction = reduction
        self.C = self.w - self.w * math.log(1 + self.w / self.epsilon)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        delta = (pred - target).abs()

        loss = torch.where(
            delta < self.w,
            self.w * torch.log(1 + delta / self.epsilon),
            delta - self.C,
        )

        if target_weight is not None:
            loss = loss * target_weight

        if self.reduction == "mean":
            if target_weight is not None:
                return loss.sum() / (target_weight.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("smooth_wing")
class SmoothWingLoss(nn.Module):
    """Smooth Wing Loss combining Wing Loss with Smooth L1.

    Args:
        w1: Wing loss width
        w2: Smooth L1 transition point
        epsilon: Wing loss curvature
    """

    def __init__(
        self,
        w1: float = 2.0,
        w2: float = 20.0,
        epsilon: float = 0.5,
        reduction: str = "mean",
    ):
        super().__init__()
        self.w1 = w1
        self.w2 = w2
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        target_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        delta = (pred - target).abs()

        # Wing loss for small errors
        C = self.w1 - self.w1 * math.log(1 + self.w1 / self.epsilon)
        wing = torch.where(
            delta < self.w1,
            self.w1 * torch.log(1 + delta / self.epsilon),
            delta - C,
        )

        # Smooth L1 for large errors
        smooth_l1 = torch.where(
            delta < self.w2,
            wing,
            delta - 0.5 * self.w2,
        )

        loss = smooth_l1

        if target_weight is not None:
            loss = loss * target_weight

        if self.reduction == "mean":
            if target_weight is not None:
                return loss.sum() / (target_weight.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Coordinate Regression Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("l1_keypoint")
class L1KeypointLoss(nn.Module):
    """L1 Loss for direct coordinate regression.

    Args:
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted coordinates (N, K, 2)
            target: Target coordinates (N, K, 2)
            visibility: Keypoint visibility (N, K)
        """
        loss = (pred - target).abs().sum(dim=-1)

        if visibility is not None:
            loss = loss * visibility

        if self.reduction == "mean":
            if visibility is not None:
                return loss.sum() / (visibility.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("smooth_l1_keypoint")
class SmoothL1KeypointLoss(nn.Module):
    """Smooth L1 Loss for coordinate regression.

    Args:
        beta: Threshold for L1/L2 transition
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(self, beta: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = F.smooth_l1_loss(pred, target, beta=self.beta, reduction="none")
        loss = loss.sum(dim=-1)

        if visibility is not None:
            loss = loss * visibility

        if self.reduction == "mean":
            if visibility is not None:
                return loss.sum() / (visibility.sum() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# OKS-based Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("oks_loss")
class OKSLoss(nn.Module):
    """Object Keypoint Similarity Loss.

    Based on COCO OKS metric converted to a loss function.

    Args:
        num_keypoints: Number of keypoints
        sigmas: Per-keypoint sigmas (COCO defaults if None)
    """

    COCO_SIGMAS = [
        0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
        0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089
    ]

    def __init__(
        self,
        num_keypoints: int = 17,
        sigmas: list[float] | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.reduction = reduction

        if sigmas is None:
            if num_keypoints == 17:
                sigmas = self.COCO_SIGMAS
            else:
                sigmas = [0.05] * num_keypoints

        self.register_buffer("sigmas", torch.tensor(sigmas))

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        visibility: torch.Tensor | None = None,
        areas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted coordinates (N, K, 2)
            target: Target coordinates (N, K, 2)
            visibility: Visibility flags (N, K)
            areas: Object areas for normalization (N,)
        """
        # Compute squared distances
        d2 = ((pred - target) ** 2).sum(dim=-1)

        # Estimate area if not provided
        if areas is None:
            with torch.no_grad():
                min_xy = target.min(dim=1).values
                max_xy = target.max(dim=1).values
                areas = (max_xy[:, 0] - min_xy[:, 0]) * (max_xy[:, 1] - min_xy[:, 1])
                areas = areas.clamp(min=1.0)

        # Variance
        var = 2 * (self.sigmas.to(d2.device) ** 2) * areas.unsqueeze(1)

        # OKS per keypoint
        oks = torch.exp(-d2 / (2 * var + 1e-8))

        if visibility is not None:
            oks = oks * visibility

        # Average OKS and convert to loss
        if visibility is not None:
            mean_oks = oks.sum(dim=1) / (visibility.sum(dim=1) + 1e-8)
        else:
            mean_oks = oks.mean(dim=1)

        loss = 1 - mean_oks

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Multi-task Pose Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("pose_loss")
class PoseLoss(nn.Module):
    """Combined loss for pose estimation.

    Args:
        heatmap_weight: Weight for heatmap loss
        offset_weight: Weight for offset regression loss
        use_target_weight: Weight by visibility
    """

    def __init__(
        self,
        heatmap_weight: float = 1.0,
        offset_weight: float = 1.0,
        use_target_weight: bool = True,
    ):
        super().__init__()
        self.heatmap_weight = heatmap_weight
        self.offset_weight = offset_weight
        self.heatmap_loss = MSEHeatmapLoss(use_target_weight=use_target_weight)
        self.offset_loss = SmoothL1KeypointLoss()

    def forward(
        self,
        pred_heatmaps: torch.Tensor,
        pred_offsets: torch.Tensor,
        target_heatmaps: torch.Tensor,
        target_offsets: torch.Tensor,
        target_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hm_loss = self.heatmap_loss(pred_heatmaps, target_heatmaps, target_weight)
        off_loss = self.offset_loss(pred_offsets, target_offsets, target_weight)

        total_loss = self.heatmap_weight * hm_loss + self.offset_weight * off_loss

        return {
            "loss": total_loss,
            "heatmap_loss": hm_loss,
            "offset_loss": off_loss,
        }


@LOSSES.register("bone_loss")
class BoneLoss(nn.Module):
    """Bone length consistency loss.

    Encourages predicted skeletons to have consistent bone lengths.

    Args:
        skeleton: List of bone connections [(joint_a, joint_b), ...]
    """

    def __init__(self, skeleton: list[tuple[int, int]], reduction: str = "mean"):
        super().__init__()
        self.skeleton = skeleton
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted coordinates (N, K, 2)
            target: Target coordinates (N, K, 2)
            visibility: Visibility flags (N, K)
        """
        losses = []

        for joint_a, joint_b in self.skeleton:
            # Compute bone lengths
            pred_bone = torch.norm(pred[:, joint_a] - pred[:, joint_b], dim=-1)
            target_bone = torch.norm(target[:, joint_a] - target[:, joint_b], dim=-1)

            bone_loss = (pred_bone - target_bone).abs()

            # Weight by visibility of both joints
            if visibility is not None:
                bone_vis = visibility[:, joint_a] * visibility[:, joint_b]
                bone_loss = bone_loss * bone_vis

            losses.append(bone_loss)

        loss = torch.stack(losses, dim=1)

        if self.reduction == "mean":
            if visibility is not None:
                return loss.sum() / (loss.numel() + 1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


@LOSSES.register("symmetry_loss")
class SymmetryLoss(nn.Module):
    """Symmetry loss for bilateral keypoint pairs.

    Encourages left-right symmetric keypoint pairs to be consistent.

    Args:
        symmetric_pairs: List of symmetric joint pairs [(left, right), ...]
    """

    def __init__(self, symmetric_pairs: list[tuple[int, int]], reduction: str = "mean"):
        super().__init__()
        self.symmetric_pairs = symmetric_pairs
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        visibility: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted coordinates (N, K, 2)
            visibility: Visibility flags (N, K)
        """
        losses = []

        for left_idx, right_idx in self.symmetric_pairs:
            left_kpt = pred[:, left_idx]
            right_kpt = pred[:, right_idx]

            # Compute distance from center
            center_x = (left_kpt[:, 0] + right_kpt[:, 0]) / 2
            left_dist = (left_kpt[:, 0] - center_x).abs()
            right_dist = (right_kpt[:, 0] - center_x).abs()

            # Symmetry loss
            sym_loss = (left_dist - right_dist).abs()

            if visibility is not None:
                pair_vis = visibility[:, left_idx] * visibility[:, right_idx]
                sym_loss = sym_loss * pair_vis

            losses.append(sym_loss)

        loss = torch.stack(losses, dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ─────────────────────────────────────────────────────────────
# Association Embedding Losses (for multi-person pose)
# ─────────────────────────────────────────────────────────────


@LOSSES.register("ae_loss")
class AssociativeEmbeddingLoss(nn.Module):
    """Associative Embedding Loss for multi-person pose estimation.

    Paper: https://arxiv.org/abs/1611.05424

    Args:
        pull_weight: Weight for pull loss (same person)
        push_weight: Weight for push loss (different persons)
        push_margin: Margin for push loss
    """

    def __init__(
        self,
        pull_weight: float = 1.0,
        push_weight: float = 1.0,
        push_margin: float = 1.0,
    ):
        super().__init__()
        self.pull_weight = pull_weight
        self.push_weight = push_weight
        self.push_margin = push_margin

    def forward(
        self,
        tags: torch.Tensor,
        joints: list[list[torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            tags: Tag predictions (N, K, H, W)
            joints: List of joint positions per person per image
        """
        pull_loss = torch.tensor(0.0, device=tags.device)
        push_loss = torch.tensor(0.0, device=tags.device)

        batch_size = tags.size(0)

        for b in range(batch_size):
            batch_joints = joints[b]
            num_persons = len(batch_joints)

            if num_persons == 0:
                continue

            # Collect mean tags per person
            person_tags = []

            for person_joints in batch_joints:
                if len(person_joints) == 0:
                    continue

                # Get tags at joint locations
                joint_tags = []
                for joint in person_joints:
                    if joint is not None and len(joint) >= 2:
                        x, y = int(joint[0]), int(joint[1])
                        if 0 <= x < tags.size(3) and 0 <= y < tags.size(2):
                            joint_tags.append(tags[b, :, y, x])

                if joint_tags:
                    joint_tags = torch.stack(joint_tags)
                    mean_tag = joint_tags.mean(dim=0)
                    person_tags.append(mean_tag)

                    # Pull loss: joints should have similar tags
                    pull_loss = pull_loss + ((joint_tags - mean_tag) ** 2).mean()

            # Push loss: different persons should have different tags
            if len(person_tags) > 1:
                person_tags = torch.stack(person_tags)
                num_persons = len(person_tags)

                for i in range(num_persons):
                    for j in range(i + 1, num_persons):
                        diff = (person_tags[i] - person_tags[j]).norm()
                        push_loss = push_loss + F.relu(self.push_margin - diff)

        total_loss = self.pull_weight * pull_loss + self.push_weight * push_loss

        return {
            "loss": total_loss,
            "pull_loss": pull_loss,
            "push_loss": push_loss,
        }

