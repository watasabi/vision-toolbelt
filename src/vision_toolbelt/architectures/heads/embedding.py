"""Embedding heads for metric learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingHead(nn.Module):
    """Simple embedding head with optional normalization.

    Args:
        in_features: Input feature dimension
        embedding_size: Output embedding dimension
        normalize: Whether to L2 normalize embeddings
    """

    def __init__(
        self,
        in_features: int,
        embedding_size: int = 512,
        normalize: bool = True,
    ):
        super().__init__()
        self.normalize = normalize

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_features, embedding_size)
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.bn(x)

        if self.normalize:
            x = F.normalize(x, p=2, dim=1)

        return x


class EmbeddingHeadWithDropout(nn.Module):
    """Embedding head with dropout for regularization.

    Args:
        in_features: Input feature dimension
        embedding_size: Output embedding dimension
        dropout: Dropout probability
        normalize: Whether to L2 normalize embeddings
    """

    def __init__(
        self,
        in_features: int,
        embedding_size: int = 512,
        dropout: float = 0.2,
        normalize: bool = True,
    ):
        super().__init__()
        self.normalize = normalize

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, embedding_size)
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.bn(x)

        if self.normalize:
            x = F.normalize(x, p=2, dim=1)

        return x

