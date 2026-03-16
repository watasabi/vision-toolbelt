"""Oriented object detection heads for rotated bounding boxes."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotatedRetinaHead(nn.Module):
    """Rotated RetinaNet head for oriented object detection.

    Extends RetinaNet with angle prediction for rotated bounding boxes.

    Args:
        in_channels: Input channels from FPN
        num_classes: Number of object classes
        num_anchors: Number of anchors per location
        num_convs: Number of conv layers in head
        angle_version: Angle representation ('le90', 'le135', 'oc')
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 15,
        num_anchors: int = 9,
        num_convs: int = 4,
        angle_version: str = "le90",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.angle_version = angle_version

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

        # Box regression subnet (5 params: cx, cy, w, h, angle)
        box_convs = []
        for _ in range(num_convs):
            box_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        self.box_convs = nn.Sequential(*box_convs)
        self.box_pred = nn.Conv2d(
            in_channels, num_anchors * 5, kernel_size=3, padding=1
        )

        self._init_weights()

    def _init_weights(self):
        for modules in [self.cls_convs, self.box_convs]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    nn.init.zeros_(m.bias)

        # Focal loss initialization
        prior_prob = 0.01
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
            cls_logits: Classification logits per level
            box_preds: Rotated box predictions (cx, cy, w, h, angle) per level
        """
        cls_logits = []
        box_preds = []

        for feature in features:
            cls_feat = self.cls_convs(feature)
            cls_logits.append(self.cls_pred(cls_feat))

            box_feat = self.box_convs(feature)
            box_preds.append(self.box_pred(box_feat))

        return cls_logits, box_preds


class OrientedRCNNHead(nn.Module):
    """Oriented R-CNN head for two-stage rotated detection.

    Paper: "Oriented R-CNN for Object Detection"
    https://arxiv.org/abs/2108.05699

    Args:
        in_channels: Input channels after RoI pooling
        roi_size: Size of RoI features
        num_classes: Number of object classes
        fc_dim: Hidden dimension for FC layers
        angle_version: Angle representation
    """

    def __init__(
        self,
        in_channels: int,
        roi_size: int = 7,
        num_classes: int = 15,
        fc_dim: int = 1024,
        angle_version: str = "le90",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.angle_version = angle_version

        self.fc1 = nn.Linear(in_channels * roi_size * roi_size, fc_dim)
        self.fc2 = nn.Linear(fc_dim, fc_dim)

        # Classification (+1 for background)
        self.cls_score = nn.Linear(fc_dim, num_classes + 1)
        # Rotated box: 5 params (dx, dy, dw, dh, dangle)
        self.bbox_pred = nn.Linear(fc_dim, 5)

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
            x: RoI features (N, C, H, W)

        Returns:
            cls_logits: Classification logits (N, num_classes + 1)
            bbox_deltas: Rotated box deltas (N, 5)
        """
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        cls_logits = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)

        return cls_logits, bbox_deltas


class RotatedFCOSHead(nn.Module):
    """Rotated FCOS head for anchor-free oriented detection.

    Extends FCOS with angle prediction.

    Args:
        in_channels: Input channels from FPN
        num_classes: Number of object classes
        num_convs: Number of conv layers
        angle_version: Angle representation
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 15,
        num_convs: int = 4,
        angle_version: str = "le90",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.angle_version = angle_version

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

        # Regression branch (5 params: l, t, r, b, angle)
        reg_convs = []
        for _ in range(num_convs):
            reg_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ])
        self.reg_convs = nn.Sequential(*reg_convs)
        self.reg_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.angle_pred = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

        # Centerness
        self.centerness_pred = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for modules in [self.cls_convs, self.reg_convs]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Focal loss initialization
        bias_value = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.cls_pred.bias, bias_value)

    def forward(
        self, features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Forward pass.

        Args:
            features: List of FPN features

        Returns:
            cls_logits: Classification logits per level
            reg_preds: Box regression (l, t, r, b) per level
            angle_preds: Angle predictions per level
            centerness: Centerness predictions per level
        """
        cls_logits = []
        reg_preds = []
        angle_preds = []
        centerness_preds = []

        for feature in features:
            cls_feat = self.cls_convs(feature)
            cls_logits.append(self.cls_pred(cls_feat))

            reg_feat = self.reg_convs(feature)
            reg_preds.append(F.relu(self.reg_pred(reg_feat)))
            angle_preds.append(self.angle_pred(reg_feat))
            centerness_preds.append(self.centerness_pred(reg_feat))

        return cls_logits, reg_preds, angle_preds, centerness_preds


class GaussianWasteHead(nn.Module):
    """Gaussian Waste head for oriented object detection.

    Uses Gaussian representation for rotated boxes, which is more
    stable for angle regression.

    Paper: "Gaussian Bounding Boxes and Probabilistic Intersection-over-Union"

    Args:
        in_channels: Input channels
        num_classes: Number of object classes
        num_convs: Number of conv layers
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 15,
        num_convs: int = 4,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Classification branch
        cls_convs = []
        for _ in range(num_convs):
            cls_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        self.cls_convs = nn.Sequential(*cls_convs)
        self.cls_pred = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)

        # Gaussian parameters: mean (2), covariance (3 for 2x2 symmetric matrix)
        # [cx, cy, sigma_xx, sigma_xy, sigma_yy]
        gauss_convs = []
        for _ in range(num_convs):
            gauss_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ])
        self.gauss_convs = nn.Sequential(*gauss_convs)
        self.gauss_pred = nn.Conv2d(in_channels, 5, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for modules in [self.cls_convs, self.gauss_convs]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        bias_value = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.cls_pred.bias, bias_value)

    def forward(
        self, features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Forward pass.

        Args:
            features: List of FPN features

        Returns:
            cls_logits: Classification logits per level
            gauss_preds: Gaussian parameters per level
        """
        cls_logits = []
        gauss_preds = []

        for feature in features:
            cls_feat = self.cls_convs(feature)
            cls_logits.append(self.cls_pred(cls_feat))

            gauss_feat = self.gauss_convs(feature)
            gauss_preds.append(self.gauss_pred(gauss_feat))

        return cls_logits, gauss_preds


class KFIoUHead(nn.Module):
    """KFIoU head using Kalman Filter for oriented box regression.

    Paper: "The KFIoU Loss for Rotated Object Detection"
    https://arxiv.org/abs/2201.12558

    Args:
        in_channels: Input channels from FPN
        num_classes: Number of object classes
        num_convs: Number of conv layers
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 15,
        num_convs: int = 4,
    ):
        super().__init__()
        self.num_classes = num_classes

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

        # Box regression (x, y, w, h, angle)
        box_convs = []
        for _ in range(num_convs):
            box_convs.extend([
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ])
        self.box_convs = nn.Sequential(*box_convs)
        self.box_pred = nn.Conv2d(in_channels, 5, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for modules in [self.cls_convs, self.box_convs]:
            for m in modules.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        bias_value = -math.log((1 - 0.01) / 0.01)
        nn.init.constant_(self.cls_pred.bias, bias_value)

    def forward(
        self, features: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Forward pass."""
        cls_logits = []
        box_preds = []

        for feature in features:
            cls_feat = self.cls_convs(feature)
            cls_logits.append(self.cls_pred(cls_feat))

            box_feat = self.box_convs(feature)
            box_preds.append(self.box_pred(box_feat))

        return cls_logits, box_preds

