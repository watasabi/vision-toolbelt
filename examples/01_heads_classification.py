"""Example: backbone + classification head (no dataset).

This script shows how to:
- Instantiate a backbone via the registry (`BACKBONES`)
- Attach a classification head (`ClassificationHead`)
- Run a forward pass on random inputs
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vision_toolbelt.architectures.heads.classification import ClassificationHead
from vision_toolbelt.architectures.registry import BACKBONES


class BackboneWithHead(nn.Module):
    """A minimal backbone+head wrapper."""

    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits.

        Args:
            x: Input batch shaped (B, C, H, W).

        Returns:
            Logits shaped (B, num_classes).
        """

        features = self.backbone(x)
        return self.head(features)


def main() -> None:
    """Run the example."""

    torch.manual_seed(0)

    backbone, num_features = BACKBONES.build("resnet18", pretrained=False)
    head = ClassificationHead(in_features=num_features, num_classes=10, dropout=0.1, pool_type="avg")

    model = BackboneWithHead(backbone=backbone, head=head).eval()

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)

    print("backbone:", type(backbone).__name__)
    print("num_features:", num_features)
    print("logits:", tuple(logits.shape))


if __name__ == "__main__":
    main()

