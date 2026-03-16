"""Example: a custom configurable architecture registered in `MODELS` (no dataset).

This script shows how to:
- Extend `BaseModel` to create a small custom architecture
- Instantiate a backbone using `BACKBONES`
- Register a model factory into `MODELS`
- Build the model by key and run a forward pass
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vision_toolbelt.architectures.base import BaseModel
from vision_toolbelt.architectures.heads.classification import ClassificationHead
from vision_toolbelt.architectures.registry import BACKBONES, MODELS


class CustomClassifier(BaseModel):
    """A simple configurable classifier built from a backbone + head.

    Args:
        backbone: Feature extractor.
        in_features: Backbone output channels / feature dimension.
        num_classes: Number of classes.
        dropout: Dropout probability used in the classification head.
        pool_type: Pooling type for 4D features ("avg", "max", "gem").
    """

    def __init__(
        self,
        backbone: nn.Module,
        in_features: int,
        num_classes: int,
        dropout: float = 0.0,
        pool_type: str = "avg",
    ) -> None:
        head = ClassificationHead(
            in_features=in_features,
            num_classes=num_classes,
            dropout=dropout,
            pool_type=pool_type,
        )
        super().__init__(backbone=backbone, head=head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits.

        Args:
            x: Input batch shaped (B, C, H, W).

        Returns:
            Logits shaped (B, num_classes).
        """

        features = self.backbone(x)
        if self.head is None:
            raise RuntimeError("CustomClassifier requires a head.")
        return self.head(features)


@MODELS.register("custom_classifier_resnet18")
def build_custom_classifier_resnet18(
    *,
    num_classes: int,
    pretrained: bool = False,
    dropout: float = 0.0,
    pool_type: str = "avg",
) -> nn.Module:
    """Factory registered in `MODELS`.

    Args:
        num_classes: Number of classes.
        pretrained: Whether to use pretrained weights for the backbone.
        dropout: Dropout probability used in the head.
        pool_type: Pooling type for 4D features ("avg", "max", "gem").

    Returns:
        A ready-to-run `nn.Module`.
    """

    backbone, num_features = BACKBONES.build("resnet18", pretrained=pretrained)
    return CustomClassifier(
        backbone=backbone,
        in_features=num_features,
        num_classes=num_classes,
        dropout=dropout,
        pool_type=pool_type,
    )


def main() -> None:
    """Run the example."""

    torch.manual_seed(0)

    model = MODELS.build(
        "custom_classifier_resnet18",
        num_classes=5,
        pretrained=False,
        dropout=0.1,
        pool_type="avg",
    ).eval()

    x = torch.randn(2, 3, 224, 224)
    y = model(x)

    print("model:", type(model).__name__)
    print("output:", tuple(y.shape))


if __name__ == "__main__":
    main()

