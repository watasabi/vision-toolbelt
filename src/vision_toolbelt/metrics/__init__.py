"""Custom metrics using TorchMetrics as base.

This module provides metrics for various computer vision tasks:
- Classification
- Retrieval / Metric Learning
- Object Detection
- Semantic / Instance / Panoptic Segmentation
- Keypoint Detection / Pose Estimation
"""

# Classification metrics
from vision_toolbelt.metrics.classification import (
    BalancedAccuracy,
    CohenKappa,
    TopKAccuracy,
    get_classification_metrics,
    get_confusion_matrix_metric,
)

# Detection metrics
from vision_toolbelt.metrics.detection import (
    CIoU,
    DIoU,
    DetectionMetrics,
    GIoU,
    IoU,
    get_detection_metrics,
)

# Keypoint / Pose metrics
from vision_toolbelt.metrics.keypoints import (
    AP_OKS,
    MPJPE,
    NME,
    OKS,
    PA_MPJPE,
    PCK,
    PCKh,
    get_keypoint_metrics,
)

# Retrieval / Embedding metrics
from vision_toolbelt.metrics.retrieval import (
    FMeasure,
    MeanAveragePrecision,
    NormalizedMutualInformation,
    RankingMetrics,
    RecallAtK,
    get_retrieval_metrics,
)

# Segmentation metrics
from vision_toolbelt.metrics.segmentation import (
    BoundaryIoU,
    DiceScore,
    FrequencyWeightedIoU,
    MeanIoU,
    MeanPixelAccuracy,
    PanopticQuality,
    PixelAccuracy,
    get_segmentation_metrics,
)

__all__ = [
    # Classification
    "get_classification_metrics",
    "get_confusion_matrix_metric",
    "TopKAccuracy",
    "BalancedAccuracy",
    "CohenKappa",
    # Retrieval
    "get_retrieval_metrics",
    "RecallAtK",
    "MeanAveragePrecision",
    "NormalizedMutualInformation",
    "FMeasure",
    "RankingMetrics",
    # Detection
    "get_detection_metrics",
    "IoU",
    "GIoU",
    "DIoU",
    "CIoU",
    "DetectionMetrics",
    # Segmentation
    "get_segmentation_metrics",
    "MeanIoU",
    "DiceScore",
    "PixelAccuracy",
    "MeanPixelAccuracy",
    "FrequencyWeightedIoU",
    "BoundaryIoU",
    "PanopticQuality",
    # Keypoints
    "get_keypoint_metrics",
    "PCK",
    "PCKh",
    "MPJPE",
    "PA_MPJPE",
    "OKS",
    "AP_OKS",
    "NME",
]
