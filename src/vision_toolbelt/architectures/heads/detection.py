"""Detection heads for object detection tasks."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPNHead(nn.Module):
    """Feature Pyramid Network (FPN) head.

    Combines multi-scale features from backbone into a unified representation.
    Used as a building block for detection and segmentation.

    Paper: "Feature Pyramid Networks for Object Detection"
    https://arxiv.org/abs/1612.03144

    Args:
        in_channels_list: List of input channels from each backbone level
        out_channels: Output channels for all levels (default 256)
        num_levels: Number of output pyramid levels
        extra_convs: Whether to add extra conv layers for higher levels
    """

    def __init__(
        self,
        in_channels_list: list[int],
        out_channels: int = 256,
        num_levels: int | None = None,
        extra_convs: bool = True,
    ):
        super().__init__()
        self.in_channels_list = in_channels_list
        self.out_channels = out_channels
        num_backbone_levels = len(in_channels_list)
        self.num_levels = num_levels or num_backbone_levels

        # Lateral connections (1x1 conv to reduce channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])

        # Output convs (3x3 to smooth after upsampling)
        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in range(num_backbone_levels)
        ])

        # Extra convs for additional pyramid levels
        if extra_convs and self.num_levels > num_backbone_levels:
            self.extra_convs = nn.ModuleList()
            for i in range(self.num_levels - num_backbone_levels):
                in_ch = in_channels_list[-1] if i == 0 else out_channels
                self.extra_convs.append(
                    nn.Conv2d(in_ch, out_channels, kernel_size=3, stride=2, padding=1)
                )
        else:
            self.extra_convs = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Forward pass.

        Args:
            features: List of feature maps from backbone [C2, C3, C4, C5]

        Returns:
            List of FPN feature maps [P2, P3, P4, P5, ...]
        """
        # Build laterals
        laterals = [
            lateral_conv(features[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )

        # Build outputs
        outputs = [
            output_conv(laterals[i])
            for i, output_conv in enumerate(self.output_convs)
        ]

        # Add extra pyramid levels
        if self.extra_convs is not None:
            for i, extra_conv in enumerate(self.extra_convs):
                if i == 0:
                    outputs.append(extra_conv(features[-1]))
                else:
                    outputs.append(extra_conv(F.relu(outputs[-1])))

        return outputs


class AnchorGenerator(nn.Module):
    """Generate anchors for detection.

    Args:
        sizes: Anchor sizes for each feature level
        aspect_ratios: Aspect ratios for anchors
        strides: Stride of each feature level
    """

    def __init__(
        self,
        sizes: list[list[int]] = [[32], [64], [128], [256], [512]],
        aspect_ratios: list[float] = [0.5, 1.0, 2.0],
        strides: list[int] = [4, 8, 16, 32, 64],
    ):
        super().__init__()
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios
        self.strides = strides

    def forward(
        self, feature_maps: list[torch.Tensor], image_size: tuple[int, int]
    ) -> torch.Tensor:
        """Generate anchors for all feature maps.

        Args:
            feature_maps: List of feature maps
            image_size: (H, W) of input image

        Returns:
            Tensor of anchors (N, 4) in xyxy format
        """
        anchors = []
        device = feature_maps[0].device

        for level, (fmap, stride, sizes) in enumerate(
            zip(feature_maps, self.strides, self.sizes)
        ):
            H, W = fmap.shape[-2:]

            # Generate grid
            shifts_x = torch.arange(0, W, device=device) * stride + stride // 2
            shifts_y = torch.arange(0, H, device=device) * stride + stride // 2
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
            shifts = torch.stack([shift_x, shift_y, shift_x, shift_y], dim=-1).reshape(-1, 4)

            # Generate base anchors for this level
            base_anchors = []
            for size in sizes:
                for ratio in self.aspect_ratios:
                    h = size / math.sqrt(ratio)
                    w = size * math.sqrt(ratio)
                    base_anchors.append([-w / 2, -h / 2, w / 2, h / 2])

            base_anchors = torch.tensor(base_anchors, device=device)

            # Combine shifts and base anchors
            level_anchors = shifts.view(-1, 1, 4) + base_anchors.view(1, -1, 4)
            anchors.append(level_anchors.reshape(-1, 4))

        return torch.cat(anchors, dim=0)


class RetinaHead(nn.Module):
    """RetinaNet detection head.

    Single-stage detector with focal loss for class imbalance.

    Paper: "Focal Loss for Dense Object Detection"
    https://arxiv.org/abs/1708.02002

    Args:
        in_channels: Input channels from FPN
        num_classes: Number of object classes
        num_anchors: Number of anchors per location (default 9)
        num_convs: Number of conv layers in head (default 4)
        prior_prob: Prior probability for focal loss initialization
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 80,
        num_anchors: int = 9,
        num_convs: int = 4,
        prior_prob: float = 0.01,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        # Classification subnet
        cls_convs = []
        for _ in range(num_convs):
            cls_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        self.cls_convs = nn.Sequential(*cls_convs)
        self.cls_pred = nn.Conv2d(
            in_channels, num_anchors * num_classes, kernel_size=3, padding=1
        )

        # Box regression subnet
        box_convs = []
        for _ in range(num_convs):
            box_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        self.box_convs = nn.Sequential(*box_convs)
        self.box_pred = nn.Conv2d(
            in_channels, num_anchors * 4, kernel_size=3, padding=1
        )

        self._init_weights(prior_prob)

    def _init_weights(self, prior_prob: float):
        for modules in [self.cls_convs, self.box_convs]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    nn.init.zeros_(m.bias)

        # Initialize classification bias for focal loss
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_value)
        nn.init.normal_(self.cls_pred.weight, std=0.01)

        nn.init.normal_(self.box_pred.weight, std=0.01)
        nn.init.zeros_(self.box_pred.bias)

    def forward(
        self, features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Forward pass.

        Args:
            features: List of FPN features

        Returns:
            cls_logits: List of classification logits per level
            box_preds: List of box predictions per level
        """
        cls_logits = []
        box_preds = []

        for feature in features:
            cls_feat = self.cls_convs(feature)
            cls_logits.append(self.cls_pred(cls_feat))

            box_feat = self.box_convs(feature)
            box_preds.append(self.box_pred(box_feat))

        return cls_logits, box_preds


class YOLOHead(nn.Module):
    """YOLO-style detection head.

    Predicts bounding boxes, objectness, and class probabilities.

    Args:
        in_channels: Input channels
        num_classes: Number of object classes
        num_anchors: Number of anchors per cell (default 3)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 80,
        num_anchors: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        # Output: [tx, ty, tw, th, objectness, class_probs...]
        self.num_outputs = 5 + num_classes

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels * 2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(
                in_channels * 2,
                num_anchors * self.num_outputs,
                kernel_size=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input feature map (B, C, H, W)

        Returns:
            Predictions (B, num_anchors, H, W, 5 + num_classes)
        """
        B, _, H, W = x.shape
        out = self.conv(x)

        # Reshape to (B, num_anchors, num_outputs, H, W)
        out = out.view(B, self.num_anchors, self.num_outputs, H, W)
        # Permute to (B, num_anchors, H, W, num_outputs)
        out = out.permute(0, 1, 3, 4, 2).contiguous()

        return out


class FasterRCNNHead(nn.Module):
    """Faster R-CNN style detection head (RoI head).

    Two-stage detector head that processes RoI features.

    Args:
        in_channels: Input channels after RoI pooling
        roi_size: Size of RoI features (default 7)
        num_classes: Number of object classes
        fc_dim: Hidden dimension for FC layers
    """

    def __init__(
        self,
        in_channels: int,
        roi_size: int = 7,
        num_classes: int = 80,
        fc_dim: int = 1024,
    ):
        super().__init__()
        self.num_classes = num_classes

        self.fc1 = nn.Linear(in_channels * roi_size * roi_size, fc_dim)
        self.fc2 = nn.Linear(fc_dim, fc_dim)

        # +1 for background class
        self.cls_score = nn.Linear(fc_dim, num_classes + 1)
        # 4 box deltas per class (or class-agnostic)
        self.bbox_pred = nn.Linear(fc_dim, 4)

        self._init_weights()

    def _init_weights(self):
        for m in [self.fc1, self.fc2]:
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(m.bias)

        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.zeros_(self.cls_score.bias)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.zeros_(self.bbox_pred.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: RoI features (N, C, H, W) where N is number of RoIs

        Returns:
            cls_logits: Classification logits (N, num_classes + 1)
            bbox_deltas: Box regression deltas (N, 4)
        """
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        cls_logits = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)

        return cls_logits, bbox_deltas


class CenterNetHead(nn.Module):
    """CenterNet detection head.

    Anchor-free detector that predicts center heatmaps.

    Paper: "Objects as Points"
    https://arxiv.org/abs/1904.07850

    Args:
        in_channels: Input channels
        num_classes: Number of object classes
        head_channels: Channels in head convs (default 64)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 80,
        head_channels: int = 64,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Heatmap head (center points)
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, num_classes, kernel_size=1),
        )

        # Width/Height head
        self.wh_head = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, 2, kernel_size=1),
        )

        # Offset head (sub-pixel offset)
        self.offset_head = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_channels, 2, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self):
        for head in [self.heatmap_head, self.wh_head, self.offset_head]:
            for m in head.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.001)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Initialize heatmap bias for focal loss
        self.heatmap_head[-1].bias.data.fill_(-2.19)  # -log((1-0.1)/0.1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input feature map

        Returns:
            heatmap: Center heatmaps (B, num_classes, H, W)
            wh: Width/Height predictions (B, 2, H, W)
            offset: Sub-pixel offsets (B, 2, H, W)
        """
        heatmap = self.heatmap_head(x)
        wh = self.wh_head(x)
        offset = self.offset_head(x)

        return heatmap, wh, offset


class FCOSHead(nn.Module):
    """FCOS (Fully Convolutional One-Stage) detection head.

    Anchor-free, per-pixel detector.

    Paper: "FCOS: Fully Convolutional One-Stage Object Detection"
    https://arxiv.org/abs/1904.01355

    Args:
        in_channels: Input channels from FPN
        num_classes: Number of object classes
        num_convs: Number of conv layers (default 4)
        centerness: Whether to predict centerness (default True)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 80,
        num_convs: int = 4,
        centerness: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.centerness = centerness

        # Classification branch
        cls_convs = []
        for _ in range(num_convs):
            cls_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ])
        self.cls_convs = nn.Sequential(*cls_convs)
        self.cls_pred = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)

        # Regression branch
        reg_convs = []
        for _ in range(num_convs):
            reg_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ])
        self.reg_convs = nn.Sequential(*reg_convs)
        self.reg_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)

        # Centerness branch (shares reg features)
        if centerness:
            self.centerness_pred = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for modules in [self.cls_convs, self.reg_convs]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Focal loss initialization for classification
        bias_value = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.cls_pred.bias, bias_value)
        nn.init.normal_(self.cls_pred.weight, std=0.01)

        nn.init.normal_(self.reg_pred.weight, std=0.01)
        nn.init.zeros_(self.reg_pred.bias)

        if self.centerness:
            nn.init.normal_(self.centerness_pred.weight, std=0.01)
            nn.init.zeros_(self.centerness_pred.bias)

    def forward(
        self, features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor] | None]:
        """Forward pass.

        Args:
            features: List of FPN features

        Returns:
            cls_logits: Classification logits per level
            reg_preds: Regression predictions (l, t, r, b) per level
            centerness: Centerness predictions per level (if enabled)
        """
        cls_logits = []
        reg_preds = []
        centerness_preds = [] if self.centerness else None

        for feature in features:
            cls_feat = self.cls_convs(feature)
            cls_logits.append(self.cls_pred(cls_feat))

            reg_feat = self.reg_convs(feature)
            reg_preds.append(F.relu(self.reg_pred(reg_feat)))  # Distances are positive

            if self.centerness:
                centerness_preds.append(self.centerness_pred(reg_feat))

        return cls_logits, reg_preds, centerness_preds

