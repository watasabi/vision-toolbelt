"""Metric learning losses using pytorch-metric-learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_metric_learning import losses as pml_losses
from pytorch_metric_learning import miners

from vision_toolbelt.losses.registry import LOSSES


# ─────────────────────────────────────────────────────────────
# Losses from pytorch-metric-learning
# ─────────────────────────────────────────────────────────────


@LOSSES.register("triplet_margin")
class TripletMarginLoss(pml_losses.TripletMarginLoss):
    """Triplet Margin Loss.

    Args:
        margin: Margin for triplet loss
        swap: Use distance swap
        smooth_loss: Use smooth loss variant
    """

    def __init__(
        self,
        margin: float = 0.05,
        swap: bool = False,
        smooth_loss: bool = False,
        **kwargs,
    ):
        super().__init__(margin=margin, swap=swap, smooth_loss=smooth_loss, **kwargs)


@LOSSES.register("arcface")
class ArcFaceLoss(pml_losses.ArcFaceLoss):
    """ArcFace Loss (Additive Angular Margin Loss).

    Paper: https://arxiv.org/abs/1801.07698

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        margin: Angular margin in degrees
        scale: Feature scale
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        margin: float = 28.6,
        scale: float = 64,
        **kwargs,
    ):
        super().__init__(
            num_classes=num_classes,
            embedding_size=embedding_size,
            margin=margin,
            scale=scale,
            **kwargs,
        )


@LOSSES.register("cosface")
class CosFaceLoss(pml_losses.CosFaceLoss):
    """CosFace Loss (Large Margin Cosine Loss).

    Paper: https://arxiv.org/abs/1801.09414

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        margin: Cosine margin
        scale: Feature scale
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        margin: float = 0.35,
        scale: float = 64,
        **kwargs,
    ):
        super().__init__(
            num_classes=num_classes,
            embedding_size=embedding_size,
            margin=margin,
            scale=scale,
            **kwargs,
        )


@LOSSES.register("contrastive")
class ContrastiveLoss(pml_losses.ContrastiveLoss):
    """Contrastive Loss.

    Args:
        pos_margin: Margin for positive pairs
        neg_margin: Margin for negative pairs
    """

    def __init__(
        self,
        pos_margin: float = 0,
        neg_margin: float = 1,
        **kwargs,
    ):
        super().__init__(pos_margin=pos_margin, neg_margin=neg_margin, **kwargs)


@LOSSES.register("ntxent")
class NTXentLoss(pml_losses.NTXentLoss):
    """NT-Xent Loss (Normalized Temperature-scaled Cross Entropy).

    Used in SimCLR and other contrastive learning methods.

    Args:
        temperature: Temperature scaling factor
    """

    def __init__(self, temperature: float = 0.07, **kwargs):
        super().__init__(temperature=temperature, **kwargs)


@LOSSES.register("circle")
class CircleLoss(pml_losses.CircleLoss):
    """Circle Loss.

    Paper: https://arxiv.org/abs/2002.10857

    Args:
        m: Margin
        gamma: Scale factor
    """

    def __init__(self, m: float = 0.4, gamma: float = 80, **kwargs):
        super().__init__(m=m, gamma=gamma, **kwargs)


@LOSSES.register("subcenter_arcface")
class SubCenterArcFaceLoss(pml_losses.SubCenterArcFaceLoss):
    """SubCenter ArcFace Loss.

    Paper: https://arxiv.org/abs/2003.09331

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        margin: Angular margin
        scale: Feature scale
        sub_centers: Number of sub-centers per class
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        margin: float = 28.6,
        scale: float = 64,
        sub_centers: int = 3,
        **kwargs,
    ):
        super().__init__(
            num_classes=num_classes,
            embedding_size=embedding_size,
            margin=margin,
            scale=scale,
            sub_centers=sub_centers,
            **kwargs,
        )


@LOSSES.register("multi_similarity")
class MultiSimilarityLoss(pml_losses.MultiSimilarityLoss):
    """Multi-Similarity Loss.

    Paper: https://arxiv.org/abs/1904.06627

    Args:
        alpha: Weight for positive pairs
        beta: Weight for negative pairs
        base: Margin base
    """

    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 50.0,
        base: float = 0.5,
        **kwargs,
    ):
        super().__init__(alpha=alpha, beta=beta, base=base, **kwargs)


@LOSSES.register("npairs")
class NPairsLoss(pml_losses.NPairsLoss):
    """N-Pairs Loss.

    Paper: https://papers.nips.cc/paper/6200-improved-deep-metric-learning-with-multi-class-n-pair-loss-objective
    """

    pass


@LOSSES.register("proxy_anchor")
class ProxyAnchorLoss(pml_losses.ProxyAnchorLoss):
    """Proxy Anchor Loss.

    Paper: https://arxiv.org/abs/2003.13911

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        margin: Margin
        alpha: Scale factor
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        margin: float = 0.1,
        alpha: float = 32,
        **kwargs,
    ):
        super().__init__(
            num_classes=num_classes,
            embedding_size=embedding_size,
            margin=margin,
            alpha=alpha,
            **kwargs,
        )


@LOSSES.register("proxy_nca")
class ProxyNCALoss(pml_losses.ProxyNCALoss):
    """Proxy-NCA Loss.

    Paper: https://arxiv.org/abs/1703.07464

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        softmax_scale: Scale for softmax
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        softmax_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            num_classes=num_classes,
            embedding_size=embedding_size,
            softmax_scale=softmax_scale,
            **kwargs,
        )


@LOSSES.register("soft_triple")
class SoftTripleLoss(pml_losses.SoftTripleLoss):
    """Soft Triple Loss.

    Paper: https://arxiv.org/abs/1909.05235

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        centers_per_class: Number of centers per class
        la: Lambda
        gamma: Regularization weight
        margin: Margin
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        centers_per_class: int = 10,
        la: float = 20,
        gamma: float = 0.1,
        margin: float = 0.01,
        **kwargs,
    ):
        super().__init__(
            num_classes=num_classes,
            embedding_size=embedding_size,
            centers_per_class=centers_per_class,
            la=la,
            gamma=gamma,
            margin=margin,
            **kwargs,
        )


@LOSSES.register("lifted_structure")
class LiftedStructureLoss(pml_losses.LiftedStructureLoss):
    """Lifted Structure Loss.

    Paper: https://arxiv.org/abs/1511.06452

    Args:
        neg_margin: Negative margin
        pos_margin: Positive margin
    """

    def __init__(
        self,
        neg_margin: float = 1.0,
        pos_margin: float = 0.0,
        **kwargs,
    ):
        super().__init__(neg_margin=neg_margin, pos_margin=pos_margin, **kwargs)


@LOSSES.register("angular")
class AngularLoss(pml_losses.AngularLoss):
    """Angular Loss.

    Paper: https://arxiv.org/abs/1708.01682

    Args:
        alpha: Angular margin in degrees
    """

    def __init__(self, alpha: float = 40, **kwargs):
        super().__init__(alpha=alpha, **kwargs)


@LOSSES.register("nca")
class NCALoss(pml_losses.NCALoss):
    """Neighborhood Component Analysis Loss.

    Args:
        softmax_scale: Scale for softmax
    """

    def __init__(self, softmax_scale: float = 1.0, **kwargs):
        super().__init__(softmax_scale=softmax_scale, **kwargs)


@LOSSES.register("infoncel")
class InfoNCELoss(pml_losses.NTXentLoss):
    """InfoNCE Loss (same as NT-Xent, commonly used name in contrastive learning).

    Args:
        temperature: Temperature scaling factor
    """

    def __init__(self, temperature: float = 0.07, **kwargs):
        super().__init__(temperature=temperature, **kwargs)


@LOSSES.register("supcon")
class SupConLoss(pml_losses.SupConLoss):
    """Supervised Contrastive Loss.

    Paper: https://arxiv.org/abs/2004.11362

    Args:
        temperature: Temperature scaling factor
    """

    def __init__(self, temperature: float = 0.07, **kwargs):
        super().__init__(temperature=temperature, **kwargs)


# ─────────────────────────────────────────────────────────────
# Custom Metric Learning Losses
# ─────────────────────────────────────────────────────────────


@LOSSES.register("center_loss")
class CenterLoss(nn.Module):
    """Center Loss for face recognition.

    Paper: https://ydwen.github.io/papers/WenECCV16.pdf

    Args:
        num_classes: Number of classes
        feat_dim: Feature dimension
        alpha: Learning rate for centers
    """

    def __init__(self, num_classes: int, feat_dim: int, alpha: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.alpha = alpha

        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size = features.size(0)
        centers_batch = self.centers[labels]
        loss = (features - centers_batch).pow(2).sum() / 2.0 / batch_size
        return loss


@LOSSES.register("sphereface")
class SphereFaceLoss(nn.Module):
    """SphereFace Loss (A-Softmax).

    Paper: https://arxiv.org/abs/1704.08063

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        m: Angular margin multiplier
        scale: Feature scale
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        m: int = 4,
        scale: float = 64.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.m = m
        self.scale = scale

        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Normalize embeddings and weights
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        # Compute cosine similarity
        cos_theta = F.linear(embeddings, weight)
        cos_theta = cos_theta.clamp(-1, 1)

        # Get cos(m*theta) using Chebyshev polynomial
        cos_m_theta = self._cos_m_theta(cos_theta, self.m)

        # Get target logits
        one_hot = F.one_hot(labels, self.num_classes).float()

        # Apply angular margin
        output = self.scale * (cos_theta - one_hot * (cos_theta - cos_m_theta))

        return F.cross_entropy(output, labels)

    def _cos_m_theta(self, cos_theta: torch.Tensor, m: int) -> torch.Tensor:
        """Compute cos(m*theta) using recurrence relation."""
        if m == 1:
            return cos_theta
        elif m == 2:
            return 2 * cos_theta**2 - 1
        elif m == 3:
            return 4 * cos_theta**3 - 3 * cos_theta
        elif m == 4:
            return 8 * cos_theta**4 - 8 * cos_theta**2 + 1
        else:
            raise ValueError(f"m={m} not supported, use 1, 2, 3, or 4")


@LOSSES.register("adaface")
class AdaFaceLoss(nn.Module):
    """AdaFace: Quality Adaptive Margin for Face Recognition.

    Paper: https://arxiv.org/abs/2204.00964

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        m: Base margin
        h: Hyperparameter
        scale: Feature scale
        t_alpha: Momentum for batch statistics
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        m: float = 0.4,
        h: float = 0.333,
        scale: float = 64.0,
        t_alpha: float = 0.01,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.m = m
        self.h = h
        self.scale = scale
        self.t_alpha = t_alpha

        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

        self.register_buffer("t", torch.zeros(1))
        self.register_buffer("batch_mean", torch.ones(1) * 20)
        self.register_buffer("batch_std", torch.ones(1) * 100)

    def forward(
        self,
        embeddings: torch.Tensor,
        norms: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        # Normalize
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity
        cos_theta = F.linear(embeddings, weight)
        cos_theta = cos_theta.clamp(-1 + 1e-7, 1 - 1e-7)

        # Update batch statistics
        with torch.no_grad():
            self.batch_mean = (
                self.batch_mean * (1 - self.t_alpha) + norms.mean() * self.t_alpha
            )
            self.batch_std = (
                self.batch_std * (1 - self.t_alpha) + norms.std() * self.t_alpha
            )

        # Compute adaptive margin
        margin_scaler = (norms - self.batch_mean) / (self.batch_std + 1e-3)
        margin_scaler = margin_scaler.clamp(-1, 1) * self.h

        # Apply margin
        one_hot = F.one_hot(labels, self.num_classes).float()
        g_angular = self.m + margin_scaler.unsqueeze(1)
        g_additive = self.m + margin_scaler.unsqueeze(1)

        theta = cos_theta.acos()
        theta_m = torch.clamp(theta + g_angular * one_hot, min=1e-4, max=3.14159)
        cos_theta_m = theta_m.cos()

        # Safe margin
        cos_theta_m = torch.where(
            one_hot.bool(),
            cos_theta_m - g_additive,
            cos_theta,
        )

        output = self.scale * cos_theta_m

        return F.cross_entropy(output, labels)


@LOSSES.register("magface")
class MagFaceLoss(nn.Module):
    """MagFace: A Universal Representation for Face Recognition and Quality Assessment.

    Paper: https://arxiv.org/abs/2103.06627

    Args:
        num_classes: Number of classes
        embedding_size: Size of embeddings
        scale: Feature scale
        l_a: Lower bound of magnitude
        u_a: Upper bound of magnitude
        l_margin: Lower bound of margin
        u_margin: Upper bound of margin
        lambda_g: Regularization weight
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int,
        scale: float = 64.0,
        l_a: float = 10,
        u_a: float = 110,
        l_margin: float = 0.45,
        u_margin: float = 0.8,
        lambda_g: float = 20,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.scale = scale
        self.l_a = l_a
        self.u_a = u_a
        self.l_margin = l_margin
        self.u_margin = u_margin
        self.lambda_g = lambda_g

        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Get magnitude and normalize
        x_norm = embeddings.norm(p=2, dim=1, keepdim=True)
        embeddings_normalized = embeddings / (x_norm + 1e-8)
        weight_normalized = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity
        cos_theta = F.linear(embeddings_normalized, weight_normalized)
        cos_theta = cos_theta.clamp(-1, 1)

        # Compute adaptive margin based on magnitude
        x_norm_clamped = x_norm.squeeze().clamp(self.l_a, self.u_a)
        ada_margin = (
            (self.u_margin - self.l_margin)
            / (self.u_a - self.l_a)
            * (x_norm_clamped - self.l_a)
            + self.l_margin
        )

        # Apply margin
        one_hot = F.one_hot(labels, self.num_classes).float()
        cos_theta_m = cos_theta - one_hot * ada_margin.unsqueeze(1)

        # Scale
        output = self.scale * cos_theta_m

        # Classification loss
        cls_loss = F.cross_entropy(output, labels)

        # Magnitude regularization (g(a) = 1/(u_a - l_a) * (a - l_a))
        g_a = 1 / (self.u_a - self.l_a) * (x_norm_clamped - self.l_a)
        mag_loss = 1 / (x_norm_clamped + 1e-8) + g_a

        return cls_loss + self.lambda_g * mag_loss.mean()


# ─────────────────────────────────────────────────────────────
# Miners (for hard negative mining)
# ─────────────────────────────────────────────────────────────


class MinerRegistry:
    """Registry for tuple miners."""

    _miners = {
        "batch_hard": miners.BatchHardMiner,
        "batch_easy_hard": miners.BatchEasyHardMiner,
        "distance_weighted": miners.DistanceWeightedMiner,
        "multi_similarity": miners.MultiSimilarityMiner,
        "pair_margin": miners.PairMarginMiner,
        "triplet_margin": miners.TripletMarginMiner,
        "angular": miners.AngularMiner,
        "hdc": miners.HDCMiner,
    }

    @classmethod
    def build(cls, name: str, **kwargs) -> miners.BaseMiner:
        """Build a miner by name."""
        if name not in cls._miners:
            available = ", ".join(cls._miners.keys())
            raise KeyError(f"Unknown miner: {name}. Available: {available}")
        return cls._miners[name](**kwargs)

    @classmethod
    def list(cls) -> list[str]:
        """List available miners."""
        return list(cls._miners.keys())


MINERS = MinerRegistry()
