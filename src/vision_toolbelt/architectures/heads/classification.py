"""Classification heads for image classification tasks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationHead(nn.Module):
    """Simple classification head for multi-class classification.

    Handles both 4D (B, C, H, W) and 2D (B, C) inputs with optional pooling.

    Args:
        in_features: Input feature dimension
        num_classes: Number of output classes
        dropout: Dropout probability (default 0.0)
        pool_type: Pooling type for 4D inputs ('avg', 'max', 'gem')
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        dropout: float = 0.0,
        pool_type: str = "avg",
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.pool_type = pool_type

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle 4D features (B, C, H, W)
        if x.dim() == 4:
            if self.pool_type == "avg":
                x = F.adaptive_avg_pool2d(x, 1)
            elif self.pool_type == "max":
                x = F.adaptive_max_pool2d(x, 1)
            elif self.pool_type == "gem":
                # GeM with default p=3
                x = x.clamp(min=1e-6).pow(3.0)
                x = F.adaptive_avg_pool2d(x, 1)
                x = x.pow(1.0 / 3.0)
            x = x.flatten(1)
        elif x.dim() != 2:
            raise ValueError(f"Expected 2D or 4D input, got {x.dim()}D")

        x = self.dropout(x)
        x = self.fc(x)

        return x

    @property
    def out_features(self) -> int:
        """Output dimension (num_classes)."""
        return self.num_classes


class ClassificationHeadWithBN(nn.Module):
    """Classification head with batch normalization before the classifier.

    Adds a batch norm layer before the final classification, which can
    help stabilize training for some architectures.

    Args:
        in_features: Input feature dimension
        num_classes: Number of output classes
        dropout: Dropout probability (default 0.0)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bn = nn.BatchNorm1d(in_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.bn(x)
        x = self.dropout(x)
        x = self.fc(x)

        return x

    @property
    def out_features(self) -> int:
        """Output dimension (num_classes)."""
        return self.num_classes


class MultiLabelHead(nn.Module):
    """Classification head for multi-label classification.

    Each class is treated as an independent binary classification.
    Uses sigmoid activation instead of softmax.

    Args:
        in_features: Input feature dimension
        num_classes: Number of possible labels
        dropout: Dropout probability (default 0.0)
        threshold: Classification threshold for inference (default 0.5)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        dropout: float = 0.0,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.threshold = threshold

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits.

        Note: Apply sigmoid during loss computation or inference.
        BCEWithLogitsLoss expects raw logits.
        """
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)
        x = self.fc(x)

        return x

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict binary labels using threshold."""
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return (probs > self.threshold).float()

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict probabilities."""
        logits = self.forward(x)
        return torch.sigmoid(logits)

    @property
    def out_features(self) -> int:
        """Output dimension (num_classes)."""
        return self.num_classes


class HierarchicalClassificationHead(nn.Module):
    """Classification head for hierarchical/coarse-to-fine classification.

    Outputs predictions at multiple levels of a class hierarchy.
    E.g., "Animal" -> "Dog" -> "Golden Retriever"

    Args:
        in_features: Input feature dimension
        num_classes_per_level: List of number of classes at each level
        dropout: Dropout probability (default 0.0)
        share_features: Whether to share features across levels
    """

    def __init__(
        self,
        in_features: int,
        num_classes_per_level: list[int],
        dropout: float = 0.0,
        share_features: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes_per_level = num_classes_per_level
        self.num_levels = len(num_classes_per_level)
        self.share_features = share_features

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # One classifier per level
        self.classifiers = nn.ModuleList([
            nn.Linear(in_features, num_classes)
            for num_classes in num_classes_per_level
        ])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass returning logits for each level.

        Returns:
            List of tensors, one per hierarchical level
        """
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)

        # Get predictions at each level
        outputs = [classifier(x) for classifier in self.classifiers]

        return outputs

    @property
    def out_features(self) -> list[int]:
        """Output dimensions for each level."""
        return self.num_classes_per_level

