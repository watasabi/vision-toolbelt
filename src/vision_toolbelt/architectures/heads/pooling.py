"""Advanced pooling heads for image retrieval and embeddings."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeMHead(nn.Module):
    """Generalized Mean Pooling head.

    GeM pooling is a learnable pooling that generalizes between max and average pooling.
    When p=1, it's equivalent to average pooling. As p increases, it approaches max pooling.

    Paper: "Fine-tuning CNN Image Retrieval with No Human Annotation"
    https://arxiv.org/abs/1711.02512

    Args:
        in_features: Input feature dimension (used for output sizing)
        p: Initial power parameter (default 3.0, learnable)
        eps: Small value for numerical stability
        learnable: Whether p is learnable
        flatten: Whether to flatten output to (B, C)
    """

    def __init__(
        self,
        in_features: int | None = None,
        p: float = 3.0,
        eps: float = 1e-6,
        learnable: bool = True,
        flatten: bool = True,
    ):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p) if learnable else p
        self.eps = eps
        self.flatten = flatten
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # Clamp to avoid negative values before power operation
        x = x.clamp(min=self.eps)

        # Get power parameter
        p = self.p if isinstance(self.p, float) else self.p.clamp(min=1.0)

        # GeM: (mean(x^p))^(1/p)
        x = x.pow(p)
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.pow(1.0 / p)

        if self.flatten:
            x = x.flatten(1)

        return x

    @property
    def out_features(self) -> int | None:
        """Output feature dimension (same as input channels)."""
        return self.in_features


class MACHead(nn.Module):
    """Maximum Activation of Convolutions (MAC) head.

    Simple max pooling over spatial dimensions. Works well for images
    with distinctive local features.

    Paper: "Visual Instance Retrieval with Deep Convolutional Networks"

    Args:
        in_features: Input feature dimension
        flatten: Whether to flatten output to (B, C)
    """

    def __init__(self, in_features: int | None = None, flatten: bool = True):
        super().__init__()
        self.flatten = flatten
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, C, 1, 1)
        x = F.adaptive_max_pool2d(x, 1)

        if self.flatten:
            x = x.flatten(1)

        return x

    @property
    def out_features(self) -> int | None:
        """Output feature dimension (same as input channels)."""
        return self.in_features


class SPoCHead(nn.Module):
    """Sum-Pooled Convolutional (SPoC) head.

    Simple sum (or average) pooling over spatial dimensions.
    Equivalent to global average pooling.

    Paper: "Aggregating Deep Convolutional Features for Image Retrieval"

    Args:
        in_features: Input feature dimension
        normalize: Whether to L2 normalize output
        flatten: Whether to flatten output to (B, C)
    """

    def __init__(
        self,
        in_features: int | None = None,
        normalize: bool = True,
        flatten: bool = True,
    ):
        super().__init__()
        self.normalize = normalize
        self.flatten = flatten
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, C, 1, 1)
        x = F.adaptive_avg_pool2d(x, 1)

        if self.flatten:
            x = x.flatten(1)

        if self.normalize:
            x = F.normalize(x, p=2, dim=1)

        return x

    @property
    def out_features(self) -> int | None:
        """Output feature dimension (same as input channels)."""
        return self.in_features


class RMACHead(nn.Module):
    """Regional Maximum Activation of Convolutions (R-MAC) head.

    Extracts MAC features from multiple regions at different scales and
    aggregates them. Good for fine-grained retrieval.

    Paper: "Particular object retrieval with integral max-pooling of CNN activations"
    https://arxiv.org/abs/1511.05879

    Args:
        in_features: Input feature dimension
        levels: Number of pyramid levels (default 3)
        normalize: Whether to L2 normalize output
    """

    def __init__(
        self,
        in_features: int | None = None,
        levels: int = 3,
        normalize: bool = True,
    ):
        super().__init__()
        self.levels = levels
        self.normalize = normalize
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        min_size = min(H, W)

        # Collect regional features
        regional_features = []

        for level in range(1, self.levels + 1):
            # Number of regions at this level
            num_regions = level

            # Region size
            region_size = 2 * min_size // (level + 1)
            if region_size < 1:
                continue

            # Stride between regions
            stride = (min_size - region_size) // max(1, num_regions - 1) if num_regions > 1 else 0

            for i in range(num_regions):
                for j in range(num_regions):
                    # Region coordinates
                    y_start = min(i * stride, H - region_size)
                    x_start = min(j * stride, W - region_size)

                    # Extract region
                    region = x[:, :, y_start : y_start + region_size, x_start : x_start + region_size]

                    # MAC pooling on region
                    region_feat = F.adaptive_max_pool2d(region, 1).flatten(1)

                    # L2 normalize each region
                    if self.normalize:
                        region_feat = F.normalize(region_feat, p=2, dim=1)

                    regional_features.append(region_feat)

        # Sum-aggregate all regional features
        if regional_features:
            x = torch.stack(regional_features, dim=0).sum(dim=0)
        else:
            # Fallback to simple MAC if no valid regions
            x = F.adaptive_max_pool2d(x, 1).flatten(1)

        # Final L2 normalization
        if self.normalize:
            x = F.normalize(x, p=2, dim=1)

        return x

    @property
    def out_features(self) -> int | None:
        """Output feature dimension (same as input channels)."""
        return self.in_features


class AttentionPoolingHead(nn.Module):
    """Self-attention pooling head.

    Learns to weight spatial locations based on their importance.
    Useful when certain regions are more discriminative than others.

    Args:
        in_features: Input feature dimension
        hidden_features: Hidden dimension for attention (default: in_features // 4)
        normalize: Whether to L2 normalize output
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        normalize: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        hidden_features = hidden_features or max(in_features // 4, 64)

        # Attention network: learns spatial importance
        self.attention = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_features, 1, kernel_size=1),
        )
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        B, C, H, W = x.shape

        # Compute attention weights: (B, 1, H, W)
        attention_weights = self.attention(x)
        attention_weights = attention_weights.view(B, 1, -1)  # (B, 1, H*W)
        attention_weights = F.softmax(attention_weights, dim=-1)

        # Reshape features: (B, C, H*W)
        x_flat = x.view(B, C, -1)

        # Weighted sum: (B, C)
        x = torch.bmm(x_flat, attention_weights.transpose(1, 2)).squeeze(-1)

        if self.normalize:
            x = F.normalize(x, p=2, dim=1)

        return x

    @property
    def out_features(self) -> int:
        """Output feature dimension (same as input channels)."""
        return self.in_features


class MultiHeadAttentionPoolingHead(nn.Module):
    """Multi-head attention pooling head.

    Uses multiple attention heads to capture different aspects of the image.

    Args:
        in_features: Input feature dimension
        num_heads: Number of attention heads
        normalize: Whether to L2 normalize output
    """

    def __init__(
        self,
        in_features: int,
        num_heads: int = 4,
        normalize: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_heads = num_heads
        self.normalize = normalize

        # One attention layer per head
        self.attention_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_features, in_features // 4, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_features // 4, 1, kernel_size=1),
            )
            for _ in range(num_heads)
        ])

        # Project concatenated features
        self.projection = nn.Linear(in_features * num_heads, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1)  # (B, C, H*W)

        head_outputs = []
        for attention in self.attention_heads:
            # Compute attention weights
            weights = attention(x).view(B, 1, -1)  # (B, 1, H*W)
            weights = F.softmax(weights, dim=-1)

            # Weighted sum
            head_out = torch.bmm(x_flat, weights.transpose(1, 2)).squeeze(-1)  # (B, C)
            head_outputs.append(head_out)

        # Concatenate and project
        x = torch.cat(head_outputs, dim=1)  # (B, C * num_heads)
        x = self.projection(x)  # (B, C)

        if self.normalize:
            x = F.normalize(x, p=2, dim=1)

        return x

    @property
    def out_features(self) -> int:
        """Output feature dimension (same as input channels)."""
        return self.in_features

