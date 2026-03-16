"""Head implementations for different tasks."""

# Embedding heads
from vision_toolbelt.architectures.heads.embedding import (
    EmbeddingHead,
    EmbeddingHeadWithDropout,
)

# Pooling heads
from vision_toolbelt.architectures.heads.pooling import (
    GeMHead,
    MACHead,
    SPoCHead,
    RMACHead,
    AttentionPoolingHead,
    MultiHeadAttentionPoolingHead,
)

# Classification heads
from vision_toolbelt.architectures.heads.classification import (
    ClassificationHead,
    ClassificationHeadWithBN,
    MultiLabelHead,
    HierarchicalClassificationHead,
)

# Multi-task heads
from vision_toolbelt.architectures.heads.multi_task import (
    MultiTaskHead,
    ClassificationEmbeddingHead,
    AttributeHead,
)

# Detection heads
from vision_toolbelt.architectures.heads.detection import (
    FPNHead,
    AnchorGenerator,
    RetinaHead,
    YOLOHead,
    FasterRCNNHead,
    CenterNetHead,
    FCOSHead,
)

# Segmentation heads
from vision_toolbelt.architectures.heads.segmentation import (
    SemanticFPNHead,
    UPerHead,
    PyramidPoolingModule,
    ASPPHead,
    InstanceSegHead,
    PanopticFPNHead,
    FCNHead,
)

# Oriented detection heads
from vision_toolbelt.architectures.heads.oriented_detection import (
    RotatedRetinaHead,
    OrientedRCNNHead,
    RotatedFCOSHead,
    GaussianWasteHead,
    KFIoUHead,
)

# Keypoint detection heads
from vision_toolbelt.architectures.heads.keypoints import (
    HeatmapHead,
    SimpleBaselineHead,
    HRNetHead,
    RegressionHead,
    IntegralHead,
    AssociativeEmbeddingHead,
    HigherHRNetHead,
)

__all__ = [
    # Embedding
    "EmbeddingHead",
    "EmbeddingHeadWithDropout",
    # Pooling
    "GeMHead",
    "MACHead",
    "SPoCHead",
    "RMACHead",
    "AttentionPoolingHead",
    "MultiHeadAttentionPoolingHead",
    # Classification
    "ClassificationHead",
    "ClassificationHeadWithBN",
    "MultiLabelHead",
    "HierarchicalClassificationHead",
    # Multi-task
    "MultiTaskHead",
    "ClassificationEmbeddingHead",
    "AttributeHead",
    # Detection
    "FPNHead",
    "AnchorGenerator",
    "RetinaHead",
    "YOLOHead",
    "FasterRCNNHead",
    "CenterNetHead",
    "FCOSHead",
    # Segmentation
    "SemanticFPNHead",
    "UPerHead",
    "PyramidPoolingModule",
    "ASPPHead",
    "InstanceSegHead",
    "PanopticFPNHead",
    "FCNHead",
    # Oriented detection
    "RotatedRetinaHead",
    "OrientedRCNNHead",
    "RotatedFCOSHead",
    "GaussianWasteHead",
    "KFIoUHead",
    # Keypoints
    "HeatmapHead",
    "SimpleBaselineHead",
    "HRNetHead",
    "RegressionHead",
    "IntegralHead",
    "AssociativeEmbeddingHead",
    "HigherHRNetHead",
]
