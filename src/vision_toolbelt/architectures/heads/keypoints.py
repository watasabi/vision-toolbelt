"""Keypoint detection heads for pose estimation and landmark detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapHead(nn.Module):
    """Heatmap-based keypoint detection head.

    Predicts a heatmap for each keypoint, where the maximum
    activation indicates the keypoint location.

    Common approach used in SimpleBaseline, HRNet, etc.

    Args:
        in_channels: Input channels
        num_keypoints: Number of keypoints to detect
        num_convs: Number of conv layers before prediction
        conv_channels: Channels in intermediate conv layers
        heatmap_size: Output heatmap size (H, W)
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 17,
        num_convs: int = 2,
        conv_channels: int = 256,
        heatmap_size: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.heatmap_size = heatmap_size

        # Conv layers
        convs = []
        for i in range(num_convs):
            in_ch = in_channels if i == 0 else conv_channels
            convs.extend([
                nn.Conv2d(in_ch, conv_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(conv_channels),
                nn.ReLU(inplace=True),
            ])
        self.convs = nn.Sequential(*convs)

        # Final heatmap prediction
        self.heatmap_pred = nn.Conv2d(conv_channels, num_keypoints, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input feature map (B, C, H, W)

        Returns:
            Heatmaps (B, num_keypoints, H', W')
        """
        x = self.convs(x)
        heatmaps = self.heatmap_pred(x)

        if self.heatmap_size is not None:
            heatmaps = F.interpolate(
                heatmaps, size=self.heatmap_size, mode="bilinear", align_corners=False
            )

        return heatmaps


class SimpleBaselineHead(nn.Module):
    """Simple Baseline head for pose estimation.

    Uses deconvolution layers to upsample and predict heatmaps.

    Paper: "Simple Baselines for Human Pose Estimation and Tracking"
    https://arxiv.org/abs/1804.06208

    Args:
        in_channels: Input channels from backbone
        num_keypoints: Number of keypoints
        num_deconv_layers: Number of deconv layers (default 3)
        num_deconv_filters: Filters in each deconv layer
        num_deconv_kernels: Kernel sizes for deconv layers
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 17,
        num_deconv_layers: int = 3,
        num_deconv_filters: tuple[int, ...] = (256, 256, 256),
        num_deconv_kernels: tuple[int, ...] = (4, 4, 4),
    ):
        super().__init__()
        self.num_keypoints = num_keypoints

        # Deconv layers for upsampling
        deconv_layers = []
        for i in range(num_deconv_layers):
            in_ch = in_channels if i == 0 else num_deconv_filters[i - 1]
            out_ch = num_deconv_filters[i]
            kernel = num_deconv_kernels[i]

            # Calculate padding for stride 2
            padding = (kernel - 1) // 2
            output_padding = kernel % 2

            deconv_layers.extend([
                nn.ConvTranspose2d(
                    in_ch, out_ch, kernel_size=kernel, stride=2,
                    padding=padding, output_padding=output_padding
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])

        self.deconv_layers = nn.Sequential(*deconv_layers)

        # Final prediction
        self.final_layer = nn.Conv2d(num_deconv_filters[-1], num_keypoints, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input features (B, C, H, W)

        Returns:
            Heatmaps (B, num_keypoints, H*8, W*8)
        """
        x = self.deconv_layers(x)
        return self.final_layer(x)


class HRNetHead(nn.Module):
    """HRNet-style head for keypoint detection.

    Aggregates multi-resolution features for high-quality heatmaps.

    Paper: "Deep High-Resolution Representation Learning for Visual Recognition"
    https://arxiv.org/abs/1908.07919

    Args:
        in_channels_list: Input channels from each HRNet stage
        num_keypoints: Number of keypoints
        output_channels: Output channels before final prediction
    """

    def __init__(
        self,
        in_channels_list: list[int],
        num_keypoints: int = 17,
        output_channels: int = 32,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints

        # Upsampling and channel reduction for each resolution
        self.fuse_layers = nn.ModuleList()
        for in_ch in in_channels_list:
            self.fuse_layers.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, output_channels, kernel_size=1),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                )
            )

        # Final prediction (on highest resolution)
        total_channels = output_channels * len(in_channels_list)
        self.final_layer = nn.Conv2d(total_channels, num_keypoints, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass.

        Args:
            features: List of multi-resolution features [high_res, ..., low_res]

        Returns:
            Heatmaps at highest resolution
        """
        target_size = features[0].shape[-2:]

        fused_features = []
        for feat, fuse_layer in zip(features, self.fuse_layers):
            x = fuse_layer(feat)
            if x.shape[-2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            fused_features.append(x)

        # Concatenate and predict
        x = torch.cat(fused_features, dim=1)
        return self.final_layer(x)


class RegressionHead(nn.Module):
    """Direct regression head for keypoint coordinates.

    Predicts (x, y) coordinates directly instead of heatmaps.
    Faster but generally less accurate than heatmap methods.

    Args:
        in_channels: Input channels
        num_keypoints: Number of keypoints
        hidden_dim: Hidden dimension for FC layers
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 17,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_keypoints * 2),  # x, y per keypoint
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input features (B, C, H, W)

        Returns:
            Keypoint coordinates (B, num_keypoints, 2)
        """
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x.view(-1, self.num_keypoints, 2)


class IntegralHead(nn.Module):
    """Integral regression head for keypoint detection.

    Combines heatmap prediction with soft-argmax for differentiable
    coordinate regression.

    Paper: "Integral Human Pose Regression"
    https://arxiv.org/abs/1711.08229

    Args:
        in_channels: Input channels
        num_keypoints: Number of keypoints
        heatmap_size: Size of intermediate heatmaps
        num_convs: Number of conv layers
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 17,
        heatmap_size: tuple[int, int] = (64, 64),
        num_convs: int = 2,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.heatmap_size = heatmap_size

        # Conv layers for heatmap
        convs = []
        for i in range(num_convs):
            convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
            ])
        self.convs = nn.Sequential(*convs)

        self.heatmap_pred = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)

        # Generate coordinate grids
        self.register_buffer("x_grid", self._make_grid(heatmap_size[1], "x"))
        self.register_buffer("y_grid", self._make_grid(heatmap_size[0], "y"))

    def _make_grid(self, size: int, axis: str) -> torch.Tensor:
        """Create normalized coordinate grid."""
        coords = torch.linspace(0, 1, size)
        if axis == "x":
            return coords.view(1, 1, 1, -1)
        else:
            return coords.view(1, 1, -1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input features (B, C, H, W)

        Returns:
            coords: Keypoint coordinates (B, num_keypoints, 2) normalized to [0, 1]
            heatmaps: Intermediate heatmaps (B, num_keypoints, H, W)
        """
        x = self.convs(x)
        heatmaps = self.heatmap_pred(x)

        # Resize to target heatmap size
        if heatmaps.shape[-2:] != self.heatmap_size:
            heatmaps = F.interpolate(
                heatmaps, size=self.heatmap_size, mode="bilinear", align_corners=False
            )

        # Soft-argmax (integral regression)
        B, K, H, W = heatmaps.shape

        # Softmax over spatial dimensions
        heatmaps_flat = heatmaps.view(B, K, -1)
        heatmaps_softmax = F.softmax(heatmaps_flat, dim=-1)
        heatmaps_softmax = heatmaps_softmax.view(B, K, H, W)

        # Compute expected coordinates
        x_coords = (heatmaps_softmax * self.x_grid).sum(dim=[2, 3])
        y_coords = (heatmaps_softmax * self.y_grid).sum(dim=[2, 3])

        coords = torch.stack([x_coords, y_coords], dim=-1)

        return coords, heatmaps


class AssociativeEmbeddingHead(nn.Module):
    """Associative Embedding head for multi-person pose estimation.

    Predicts tag embeddings to group keypoints belonging to the same person.

    Paper: "Associative Embedding: End-to-End Learning for Joint Detection and Grouping"
    https://arxiv.org/abs/1611.05424

    Args:
        in_channels: Input channels
        num_keypoints: Number of keypoints
        embedding_dim: Dimension of tag embeddings (default 1)
        num_convs: Number of conv layers
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 17,
        embedding_dim: int = 1,
        num_convs: int = 2,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.embedding_dim = embedding_dim

        # Shared conv layers
        convs = []
        for i in range(num_convs):
            convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
            ])
        self.convs = nn.Sequential(*convs)

        # Heatmap prediction
        self.heatmap_pred = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)

        # Tag embedding prediction
        self.tag_pred = nn.Conv2d(in_channels, num_keypoints * embedding_dim, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input features (B, C, H, W)

        Returns:
            heatmaps: Keypoint heatmaps (B, num_keypoints, H, W)
            tags: Tag embeddings (B, num_keypoints, embedding_dim, H, W)
        """
        x = self.convs(x)

        heatmaps = self.heatmap_pred(x)

        tags = self.tag_pred(x)
        B, _, H, W = tags.shape
        tags = tags.view(B, self.num_keypoints, self.embedding_dim, H, W)

        return heatmaps, tags


class HigherHRNetHead(nn.Module):
    """HigherHRNet head for multi-scale multi-person pose estimation.

    Paper: "HigherHRNet: Scale-Aware Representation Learning for Bottom-Up Human Pose Estimation"
    https://arxiv.org/abs/1908.10357

    Args:
        in_channels: Input channels
        num_keypoints: Number of keypoints
        num_scales: Number of output scales (default 2)
    """

    def __init__(
        self,
        in_channels: int,
        num_keypoints: int = 17,
        num_scales: int = 2,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.num_scales = num_scales

        # Multi-scale heads
        self.scale_heads = nn.ModuleList()
        for _ in range(num_scales):
            self.scale_heads.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels, num_keypoints, kernel_size=1),
                )
            )

        # Deconv for higher resolution
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass.

        Args:
            x: Input features (B, C, H, W)

        Returns:
            List of heatmaps at different scales
        """
        outputs = []

        # First scale (original resolution)
        outputs.append(self.scale_heads[0](x))

        # Higher scales (upsampled)
        upsampled = x
        for i in range(1, self.num_scales):
            upsampled = self.deconv(upsampled)
            outputs.append(self.scale_heads[i](upsampled))

        return outputs

