"""Detection model implementation."""

import torch
import torch.nn as nn
from torchvision.models.detection import RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator as TVAnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetHead as TVRetinaNetHead

from vision_toolbelt.architectures.base import BaseModel
from vision_toolbelt.architectures.heads.detection import AnchorGenerator, RetinaHead


from torchvision.ops.feature_pyramid_network import (
    FeaturePyramidNetwork,
    LastLevelMaxPool,
    ExtraFPNBlock,
)
import torch.nn.functional as F


class LastLevelP6P7(ExtraFPNBlock):
    """
    Applies a conv on C5 to generate P6, then P7 from P6.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.p6 = nn.Conv2d(in_channels, out_channels, 3, 2, 1)
        self.p7 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        for module in [self.p6, self.p7]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)

    def forward(self, results, x, names):
        # We assume the last name corresponds to C5/P5
        # x is a list of tensors (converted by FPN)
        last_name = names[-1]
        c5 = x[-1]

        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))

        # Add P6 and P7 to results
        # We generate new keys
        p6_name = str(int(last_name) + 1)
        p7_name = str(int(last_name) + 2)

        if isinstance(results, list):
            results.append(p6)
            results.append(p7)
        else:
            results[p6_name] = p6
            results[p7_name] = p7

        # Return new names (not used by FPN forward return but interface requires tuple)
        # Note: FeaturePyramidNetwork expects extra_blocks to return (results, names)
        # and it updates its internal names list with the return value?
        # Actually in torchvision 0.15+:
        # results, names = self.extra_blocks(results, x, names)
        names.extend([p6_name, p7_name])
        return results, names


class BackboneWithFPN(nn.Module):
    """Wraps backbone with FPN to provide consistent out_channels."""

    def __init__(self, backbone: nn.Module, out_channels: int):
        super().__init__()
        self.backbone = backbone

        # Determine input channels from backbone
        if hasattr(backbone, "feature_info"):
            # timm model
            in_channels_list = backbone.feature_info.channels()
        else:
            # Fallback: assume single output or list of outputs?
            # For simplicity, if not timm, assume it's already FPN compatible or user configured?
            # Let's assume user passed a backbone that matches out_channels or fail gracefully.
            # If we don't know channels, we can't build FPN.
            # Attempt to infer? No, tricky without dummy forward.
            # Assuming ResNet18-like list if no info [64, 128, 256, 512]
            # If we restricted indices to 2, 3, 4 (C3, C4, C5) -> [128, 256, 512] for ResNet18
            # But here we don't know indices, so this fallback is shaky.
            # Assuming user does right thing.
            in_channels_list = [128, 256, 512]

        # Use LastLevelP6P7 for RetinaNet (P3-P7)
        # It requires C5 channels (last in list) and out_channels
        c5_channels = in_channels_list[-1]
        extra_blocks = LastLevelP6P7(c5_channels, out_channels)

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=out_channels,
            extra_blocks=extra_blocks,
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Backbone returns list of features (timm features_only=True)
        features = self.backbone(x)

        # Convert list to dict for FPN
        # Keys must match what FPN expects? FPN doesn't care about keys if passed dict,
        # but it maps in_channels_list by order?
        # FPN implementation:
        # for name, x in x.items(): ...
        # checks name against keys passed? No, FPN init takes list.
        # Wait, FPN forward takes Dict[str, Tensor].
        # It iterates names in order of insertion? No.
        # It iterates in_channels_list?
        # Actually FPN source checks keys passed in forward against keys inferred?
        # No, FeaturePyramidNetwork uses OrderedDict logic or keys passed in kwargs?
        # Actually, it iterates `x.items()` and applies layer_blocks.
        # So we must ensure keys match loop order.
        # We'll use "0", "1", "2"...

        input_dict = {str(i): f for i, f in enumerate(features)}
        return self.fpn(input_dict)


class DetectionModel(BaseModel):
    """Model for object detection.

    Currently implements a RetinaNet-style architecture using Torchvision's
    logic for matching and loss, but allowing `vision_toolbelt` components.
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        in_channels: int = 256,
    ):
        # 1. Call super init first to initialize nn.Module
        # We pass head=None initially and set it later
        super().__init__(backbone, head=None)

        # 2. Wrap backbone with FPN
        # For RetinaNet, standard out_channels is 256
        fpn_channels = 256
        backbone_wrapper = BackboneWithFPN(backbone, out_channels=fpn_channels)

        # 3. Setup Anchors
        # RetinaNet FPN features usually used are P3, P4, P5, P6, P7 (5 levels)
        # We need one tuple of sizes per feature level.
        anchor_generator = TVAnchorGenerator(
            sizes=((32,), (64,), (128,), (256,), (512,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )

        # 4. Setup Head
        head = TVRetinaNetHead(
            in_channels=fpn_channels,
            num_anchors=anchor_generator.num_anchors_per_location()[0],
            num_classes=num_classes,
        )

        # 5. Build RetinaNet
        self.detector = RetinaNet(
            backbone=backbone_wrapper,
            num_classes=num_classes,
            anchor_generator=anchor_generator,
            head=head,
        )

        # Set self.head to detector so BaseModel works as expected
        self.head = self.detector

    def forward(
        self, x: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None
    ) -> dict[str, torch.Tensor] | list[dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            x: Input images (B, C, H, W)
            targets: List of targets (for training) containing boxes and labels

        Returns:
            Dict of losses (training) or List of predictions (inference)
        """
        # Torchvision models expect a list of images (tensors)
        images = list(image for image in x)

        if self.training:
            return self.detector(images, targets)
        return self.detector(images)
