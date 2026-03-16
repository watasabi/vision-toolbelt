"""Segmentation heads for semantic, instance, and panoptic segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticFPNHead(nn.Module):
    """Semantic FPN head for semantic segmentation.

    Simple and effective semantic segmentation head that
    aggregates multi-scale FPN features.

    Paper: "Panoptic Feature Pyramid Networks"
    https://arxiv.org/abs/1901.02446

    Args:
        in_channels: Input channels from FPN (same for all levels)
        num_classes: Number of semantic classes
        inner_channels: Intermediate channels (default 128)
        num_levels: Number of FPN levels to use
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 19,
        inner_channels: int = 128,
        num_levels: int = 4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_levels = num_levels

        # Scale heads - process each FPN level
        self.scale_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, inner_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, inner_channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(num_levels)
        ])

        # Final prediction
        self.seg_head = nn.Conv2d(inner_channels, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass.

        Args:
            features: List of FPN features [P2, P3, P4, P5]

        Returns:
            Segmentation logits at 1/4 scale (B, num_classes, H/4, W/4)
        """
        target_size = features[0].shape[-2:]

        # Process and upsample each level
        fused = None
        for i, (feat, scale_head) in enumerate(zip(features, self.scale_heads)):
            x = scale_head(feat)

            # Upsample to target size
            if x.shape[-2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)

            fused = x if fused is None else fused + x

        return self.seg_head(fused)


class UPerHead(nn.Module):
    """Unified Perceptual Parsing (UPerNet) head.

    Multi-scale aggregation head for semantic segmentation.

    Paper: "Unified Perceptual Parsing for Scene Understanding"
    https://arxiv.org/abs/1807.10221

    Args:
        in_channels_list: Input channels from each backbone level
        channels: Intermediate channels (default 512)
        num_classes: Number of semantic classes
        pool_scales: Scales for PPM (Pyramid Pooling Module)
    """

    def __init__(
        self,
        in_channels_list: list[int],
        channels: int = 512,
        num_classes: int = 19,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels_list = in_channels_list

        # Pyramid Pooling Module (on highest resolution)
        self.ppm = PyramidPoolingModule(
            in_channels=in_channels_list[-1],
            out_channels=channels,
            pool_scales=pool_scales,
        )

        # Lateral convs for FPN-like structure
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, channels, kernel_size=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            for in_ch in in_channels_list[:-1]
        ])

        # FPN convs
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(len(in_channels_list) - 1)
        ])

        # Bottleneck after concatenation
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels * len(in_channels_list), channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Final classifier
        self.seg_head = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass.

        Args:
            features: List of backbone features [C1, C2, C3, C4]

        Returns:
            Segmentation logits
        """
        # PPM on last feature
        ppm_out = self.ppm(features[-1])

        # FPN path
        fpn_features = [ppm_out]
        for i in range(len(self.lateral_convs) - 1, -1, -1):
            lateral = self.lateral_convs[i](features[i])
            
            # Upsample and add
            prev_size = lateral.shape[-2:]
            upsampled = F.interpolate(fpn_features[-1], size=prev_size, mode="bilinear", align_corners=False)
            fpn_out = self.fpn_convs[i](lateral + upsampled)
            fpn_features.append(fpn_out)

        # Reverse to get [P1, P2, P3, P4]
        fpn_features = fpn_features[::-1]

        # Upsample all to same size and concatenate
        target_size = fpn_features[0].shape[-2:]
        concat_features = []
        for feat in fpn_features:
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            concat_features.append(feat)

        fused = torch.cat(concat_features, dim=1)
        fused = self.bottleneck(fused)

        return self.seg_head(fused)


class PyramidPoolingModule(nn.Module):
    """Pyramid Pooling Module from PSPNet.

    Paper: "Pyramid Scene Parsing Network"
    https://arxiv.org/abs/1612.01105

    Args:
        in_channels: Input channels
        out_channels: Output channels
        pool_scales: Pool sizes (default (1, 2, 3, 6))
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
    ):
        super().__init__()
        self.pool_scales = pool_scales

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for scale in pool_scales
        ])

        # Bottleneck for concatenated features
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + out_channels * len(pool_scales), out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        h, w = x.shape[-2:]

        pool_outputs = [x]
        for stage in self.stages:
            out = stage(x)
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            pool_outputs.append(out)

        return self.bottleneck(torch.cat(pool_outputs, dim=1))


class ASPPHead(nn.Module):
    """Atrous Spatial Pyramid Pooling head from DeepLab.

    Paper: "Rethinking Atrous Convolution for Semantic Image Segmentation"
    https://arxiv.org/abs/1706.05587

    Args:
        in_channels: Input channels
        out_channels: Output channels
        num_classes: Number of semantic classes
        atrous_rates: Dilation rates for ASPP (default (6, 12, 18))
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        num_classes: int = 19,
        atrous_rates: tuple[int, ...] = (6, 12, 18),
    ):
        super().__init__()
        self.num_classes = num_classes

        # ASPP modules
        modules = [
            # 1x1 conv
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]

        # Atrous convolutions
        for rate in atrous_rates:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=rate, dilation=rate),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )

        # Image pooling
        modules.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        )

        self.aspp_modules = nn.ModuleList(modules)

        # Project concatenated features
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (2 + len(atrous_rates)), out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

        self.classifier = nn.Conv2d(out_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        h, w = x.shape[-2:]

        outputs = []
        for i, module in enumerate(self.aspp_modules):
            out = module(x)
            # Upsample image pooling result
            if out.shape[-1] == 1:
                out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            outputs.append(out)

        x = torch.cat(outputs, dim=1)
        x = self.project(x)
        return self.classifier(x)


class InstanceSegHead(nn.Module):
    """Instance segmentation head (Mask R-CNN style).

    Predicts binary masks for each RoI.

    Paper: "Mask R-CNN"
    https://arxiv.org/abs/1703.06870

    Args:
        in_channels: Input channels from RoI features
        num_convs: Number of conv layers
        conv_channels: Channels in conv layers
        num_classes: Number of instance classes
        mask_size: Output mask resolution (default 28)
    """

    def __init__(
        self,
        in_channels: int,
        num_convs: int = 4,
        conv_channels: int = 256,
        num_classes: int = 80,
        mask_size: int = 28,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.mask_size = mask_size

        # Conv layers
        convs = []
        for i in range(num_convs):
            in_ch = in_channels if i == 0 else conv_channels
            convs.extend([
                nn.Conv2d(in_ch, conv_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        self.convs = nn.Sequential(*convs)

        # Upsample + predict
        self.deconv = nn.ConvTranspose2d(conv_channels, conv_channels, kernel_size=2, stride=2)
        self.mask_pred = nn.Conv2d(conv_channels, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: RoI features (N, C, H, W)

        Returns:
            Mask logits (N, num_classes, mask_size, mask_size)
        """
        x = self.convs(x)
        x = F.relu(self.deconv(x))
        return self.mask_pred(x)


class PanopticFPNHead(nn.Module):
    """Panoptic FPN head for panoptic segmentation.

    Combines semantic and instance segmentation.

    Paper: "Panoptic Feature Pyramid Networks"
    https://arxiv.org/abs/1901.02446

    Args:
        in_channels: Input channels from FPN
        num_stuff_classes: Number of stuff (background) classes
        num_thing_classes: Number of thing (instance) classes
        inner_channels: Intermediate channels
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_stuff_classes: int = 53,
        num_thing_classes: int = 80,
        inner_channels: int = 128,
    ):
        super().__init__()
        self.num_stuff_classes = num_stuff_classes
        self.num_thing_classes = num_thing_classes

        # Semantic branch
        self.semantic_head = SemanticFPNHead(
            in_channels=in_channels,
            num_classes=num_stuff_classes + num_thing_classes,
            inner_channels=inner_channels,
        )

        # Instance branch uses separate detection + mask head
        # (typically uses Mask R-CNN style head - see InstanceSegHead)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass for semantic branch.

        Args:
            features: List of FPN features

        Returns:
            Semantic segmentation logits
        """
        return self.semantic_head(features)


class FCNHead(nn.Module):
    """Fully Convolutional Network head.

    Classic FCN-style head with simple conv + upsample.

    Args:
        in_channels: Input channels
        num_classes: Number of semantic classes
        channels: Intermediate channels (default 256)
        num_convs: Number of conv layers (default 2)
        dropout: Dropout rate (default 0.1)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: int = 256,
        num_convs: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes

        convs = []
        for i in range(num_convs):
            in_ch = in_channels if i == 0 else channels
            convs.extend([
                nn.Conv2d(in_ch, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ])

        self.convs = nn.Sequential(*convs)
        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.convs(x)
        x = self.dropout(x)
        return self.classifier(x)

