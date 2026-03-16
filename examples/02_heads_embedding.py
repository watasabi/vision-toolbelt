"""Example: same backbone for embeddings with different pooling heads (no dataset).

This script shows how to:
- Reuse the SAME backbone for a different task (retrieval / metric learning)
- Mix pooling heads (e.g., GeM/MAC) with an embedding projection head
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vision_toolbelt.architectures.heads.embedding import EmbeddingHeadWithDropout
from vision_toolbelt.architectures.heads.pooling import GeMHead, MACHead
from vision_toolbelt.architectures.registry import BACKBONES


class RetrievalBackbone(nn.Module):
    """Backbone -> pooling -> embedding."""

    def __init__(self, backbone: nn.Module, pooling: nn.Module, embed: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.embed = embed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute embeddings.

        Args:
            x: Input batch shaped (B, C, H, W).

        Returns:
            Embeddings shaped (B, D).
        """

        features = self.backbone(x)

        # Some backbones may return 2D already; pooling heads expect 4D.
        if features.dim() == 2:
            return self.embed(features.unsqueeze(-1).unsqueeze(-1))

        pooled = self.pooling(features)

        # Embedding heads expect 4D features (B, C, H, W).
        if pooled.dim() == 2:
            pooled = pooled.unsqueeze(-1).unsqueeze(-1)

        return self.embed(pooled)


def main() -> None:
    """Run the example."""

    torch.manual_seed(0)

    backbone, num_features = BACKBONES.build("resnet18", pretrained=False)
    x = torch.randn(4, 3, 224, 224)

    # Option A: GeM pooling -> embeddings
    gem = GeMHead(in_features=num_features, p=3.0, learnable=True, flatten=True)
    embed = EmbeddingHeadWithDropout(in_features=num_features, embedding_size=128, dropout=0.2, normalize=True)
    model_gem = RetrievalBackbone(backbone=backbone, pooling=gem, embed=embed).eval()
    z_gem = model_gem(x)

    # Option B: MAC pooling -> embeddings (same backbone)
    mac = MACHead(in_features=num_features, flatten=True)
    model_mac = RetrievalBackbone(backbone=backbone, pooling=mac, embed=embed).eval()
    z_mac = model_mac(x)

    print("embeddings (GeM):", tuple(z_gem.shape))
    print("embeddings (MAC):", tuple(z_mac.shape))
    print("cosine similarity [0] (GeM vs MAC):", float((z_gem[0] * z_mac[0]).sum().item()))


if __name__ == "__main__":
    main()

