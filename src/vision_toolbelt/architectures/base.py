"""Base architecture/model building blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """Base class for all architectures.

    This class standardizes the notion of **backbone** (feature extractor) plus
    an optional **head** (task-specific projection).

    Args:
        backbone: Feature extractor module.
        head: Optional task head module.
    """

    def __init__(self, backbone: nn.Module, head: nn.Module | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input tensor, usually shaped (B, C, H, W).

        Returns:
            Model output tensor.
        """

        raise NotImplementedError

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract backbone features.

        Args:
            x: Input tensor.

        Returns:
            Backbone features.
        """

        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (disable gradients)."""

        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters (enable gradients)."""

        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count parameters in the model.

        Args:
            trainable_only: If True, only counts parameters with `requires_grad=True`.

        Returns:
            Number of parameters.
        """

        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


class ClassificationModel(BaseModel):
    """Model for image classification."""

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        in_features: int,
        dropout: float = 0.0,
    ):
        # Head without pooling - we handle pooling in forward based on feature dims
        head = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(in_features, num_classes),
        )
        super().__init__(backbone, head)
        self.num_classes = num_classes
        self._pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a classification forward pass.

        Args:
            x: Input tensor shaped (B, C, H, W).

        Returns:
            Logits shaped (B, num_classes).

        Raises:
            ValueError: If backbone returns features with unsupported rank.
        """

        features = self.backbone(x)

        # Handle both 4D (B, C, H, W) and 2D (B, C) features
        if features.dim() == 4:
            features = self._pool(features)
            features = features.flatten(1)
        elif features.dim() != 2:
            raise ValueError(f"Expected 2D or 4D features, got {features.dim()}D")

        return self.head(features)


class EmbeddingModel(BaseModel):
    """Model for metric learning / embeddings."""

    def __init__(
        self,
        backbone: nn.Module,
        in_features: int,
        embedding_size: int = 512,
        normalize: bool = True,
        dropout: float = 0.0,
    ):
        # Head without pooling - we handle pooling in forward based on feature dims
        head = nn.Sequential(
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(in_features, embedding_size),
            nn.BatchNorm1d(embedding_size),
        )
        super().__init__(backbone, head)
        self.embedding_size = embedding_size
        self.normalize = normalize
        self._pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run an embedding forward pass.

        Args:
            x: Input tensor shaped (B, C, H, W).

        Returns:
            Embeddings shaped (B, embedding_size).

        Raises:
            ValueError: If backbone returns features with unsupported rank.
        """

        features = self.backbone(x)

        # Handle both 4D (B, C, H, W) and 2D (B, C) features
        if features.dim() == 4:
            features = self._pool(features)
            features = features.flatten(1)
        elif features.dim() != 2:
            raise ValueError(f"Expected 2D or 4D features, got {features.dim()}D")

        embeddings = self.head(features)

        if self.normalize:
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings

