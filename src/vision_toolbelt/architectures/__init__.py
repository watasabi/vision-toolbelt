"""Architecture components - backbones, heads and models."""

from vision_toolbelt.architectures.base import BaseModel, ClassificationModel, EmbeddingModel
from vision_toolbelt.architectures.detection import DetectionModel
from vision_toolbelt.architectures.registry import BACKBONES, MODELS, Registry

# Import all heads
from vision_toolbelt.architectures.heads import (
    # Embedding
    EmbeddingHead,
    EmbeddingHeadWithDropout,
    # Pooling
    GeMHead,
    MACHead,
    SPoCHead,
    RMACHead,
    AttentionPoolingHead,
    MultiHeadAttentionPoolingHead,
    # Classification
    ClassificationHead,
    ClassificationHeadWithBN,
    MultiLabelHead,
    HierarchicalClassificationHead,
    # Multi-task
    MultiTaskHead,
    ClassificationEmbeddingHead,
    AttributeHead,
    # Detection
    FPNHead,
    AnchorGenerator,
    RetinaHead,
    YOLOHead,
    FasterRCNNHead,
    CenterNetHead,
    FCOSHead,
    # Segmentation
    SemanticFPNHead,
    UPerHead,
    PyramidPoolingModule,
    ASPPHead,
    InstanceSegHead,
    PanopticFPNHead,
    FCNHead,
    # Oriented detection
    RotatedRetinaHead,
    OrientedRCNNHead,
    RotatedFCOSHead,
    GaussianWasteHead,
    KFIoUHead,
    # Keypoints
    HeatmapHead,
    SimpleBaselineHead,
    HRNetHead,
    RegressionHead,
    IntegralHead,
    AssociativeEmbeddingHead,
    HigherHRNetHead,
)

# Import backbones to register them (triggers @BACKBONES.register decorators)
from vision_toolbelt.architectures import backbones as _backbones  # noqa: F401

__all__ = [
    # Base models
    "BaseModel",
    "ClassificationModel",
    "EmbeddingModel",
    "DetectionModel",
    # Registry
    "Registry",
    "BACKBONES",
    "MODELS",
    # Embedding heads
    "EmbeddingHead",
    "EmbeddingHeadWithDropout",
    # Pooling heads
    "GeMHead",
    "MACHead",
    "SPoCHead",
    "RMACHead",
    "AttentionPoolingHead",
    "MultiHeadAttentionPoolingHead",
    # Classification heads
    "ClassificationHead",
    "ClassificationHeadWithBN",
    "MultiLabelHead",
    "HierarchicalClassificationHead",
    # Multi-task heads
    "MultiTaskHead",
    "ClassificationEmbeddingHead",
    "AttributeHead",
    # Detection heads
    "FPNHead",
    "AnchorGenerator",
    "RetinaHead",
    "YOLOHead",
    "FasterRCNNHead",
    "CenterNetHead",
    "FCOSHead",
    # Segmentation heads
    "SemanticFPNHead",
    "UPerHead",
    "PyramidPoolingModule",
    "ASPPHead",
    "InstanceSegHead",
    "PanopticFPNHead",
    "FCNHead",
    # Oriented detection heads
    "RotatedRetinaHead",
    "OrientedRCNNHead",
    "RotatedFCOSHead",
    "GaussianWasteHead",
    "KFIoUHead",
    # Keypoint heads
    "HeatmapHead",
    "SimpleBaselineHead",
    "HRNetHead",
    "RegressionHead",
    "IntegralHead",
    "AssociativeEmbeddingHead",
    "HigherHRNetHead",
]
