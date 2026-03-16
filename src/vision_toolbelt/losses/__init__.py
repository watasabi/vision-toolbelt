"""Loss functions for various computer vision tasks."""

from vision_toolbelt.losses.registry import LOSSES

# Classification losses
from vision_toolbelt.losses.classification import (
    AsymmetricLoss,
    BCEWithLogitsLoss,
    ClassBalancedCrossEntropyLoss,
    CosineEmbeddingLoss,
    CrossEntropyLoss,
    FocalLoss,
    HingeEmbeddingLoss,
    KLDivergenceLoss,
    LabelSmoothingLoss,
    MarginRankingLoss,
    MixupCrossEntropyLoss,
    MultiLabelMarginLoss,
    MultiLabelSoftMarginLoss,
    MultiMarginLoss,
    PolyLoss,
    SeqLossCrossEntropy,
    SoftTargetCrossEntropyLoss,
)

# Metric learning losses
from vision_toolbelt.losses.metric_learning import (
    AdaFaceLoss,
    AngularLoss,
    ArcFaceLoss,
    CenterLoss,
    CircleLoss,
    ContrastiveLoss,
    CosFaceLoss,
    InfoNCELoss,
    LiftedStructureLoss,
    MagFaceLoss,
    MINERS,
    MultiSimilarityLoss,
    NCALoss,
    NPairsLoss,
    NTXentLoss,
    ProxyAnchorLoss,
    ProxyNCALoss,
    SoftTripleLoss,
    SphereFaceLoss,
    SubCenterArcFaceLoss,
    SupConLoss,
    TripletMarginLoss,
)

# Detection losses
from vision_toolbelt.losses.detection import (
    BalancedL1Loss,
    CIoULoss,
    DIoULoss,
    EIoULoss,
    FCOSLoss,
    FocalLossForDetection,
    GIoULoss,
    IoULoss,
    QualityFocalLoss,
    SIoULoss,
    SmoothL1Loss,
    VarifocalLoss,
    YOLOLoss,
)

# Segmentation losses
from vision_toolbelt.losses.segmentation import (
    BCEDiceLoss,
    BoundaryLoss,
    CEDiceLoss,
    DiceLoss,
    FocalDiceLoss,
    FocalTverskyLoss,
    GeneralizedDiceLoss,
    HausdorffDTLoss,
    LovaszHingeLoss,
    LovaszSoftmaxLoss,
    MaskLoss,
    OHEMCrossEntropyLoss,
    PanopticLoss,
    TverskyLoss,
)

# Keypoint losses
from vision_toolbelt.losses.keypoints import (
    AdaptiveWingLoss,
    AssociativeEmbeddingLoss,
    BoneLoss,
    L1KeypointLoss,
    MSEHeatmapLoss,
    OKSLoss,
    PoseLoss,
    SmoothL1KeypointLoss,
    SmoothWingLoss,
    SymmetryLoss,
    WingLoss,
)

__all__ = [
    "LOSSES",
    "MINERS",
    # ─────────────────────────────────────────────────────────────
    # Classification
    # ─────────────────────────────────────────────────────────────
    "CrossEntropyLoss",
    "FocalLoss",
    "LabelSmoothingLoss",
    "BCEWithLogitsLoss",
    "AsymmetricLoss",
    "PolyLoss",
    "ClassBalancedCrossEntropyLoss",
    "SoftTargetCrossEntropyLoss",
    "KLDivergenceLoss",
    "MarginRankingLoss",
    "HingeEmbeddingLoss",
    "CosineEmbeddingLoss",
    "MultiMarginLoss",
    "MultiLabelMarginLoss",
    "MultiLabelSoftMarginLoss",
    "MixupCrossEntropyLoss",
    "SeqLossCrossEntropy",
    # ─────────────────────────────────────────────────────────────
    # Metric Learning
    # ─────────────────────────────────────────────────────────────
    "TripletMarginLoss",
    "ArcFaceLoss",
    "CosFaceLoss",
    "ContrastiveLoss",
    "NTXentLoss",
    "CircleLoss",
    "SubCenterArcFaceLoss",
    "MultiSimilarityLoss",
    "NPairsLoss",
    "ProxyAnchorLoss",
    "ProxyNCALoss",
    "SoftTripleLoss",
    "LiftedStructureLoss",
    "AngularLoss",
    "NCALoss",
    "InfoNCELoss",
    "SupConLoss",
    "CenterLoss",
    "SphereFaceLoss",
    "AdaFaceLoss",
    "MagFaceLoss",
    # ─────────────────────────────────────────────────────────────
    # Detection
    # ─────────────────────────────────────────────────────────────
    "IoULoss",
    "GIoULoss",
    "DIoULoss",
    "CIoULoss",
    "EIoULoss",
    "SIoULoss",
    "FocalLossForDetection",
    "QualityFocalLoss",
    "VarifocalLoss",
    "SmoothL1Loss",
    "BalancedL1Loss",
    "YOLOLoss",
    "FCOSLoss",
    # ─────────────────────────────────────────────────────────────
    # Segmentation
    # ─────────────────────────────────────────────────────────────
    "DiceLoss",
    "GeneralizedDiceLoss",
    "TverskyLoss",
    "FocalTverskyLoss",
    "LovaszHingeLoss",
    "LovaszSoftmaxLoss",
    "BoundaryLoss",
    "HausdorffDTLoss",
    "BCEDiceLoss",
    "CEDiceLoss",
    "FocalDiceLoss",
    "MaskLoss",
    "PanopticLoss",
    "OHEMCrossEntropyLoss",
    # ─────────────────────────────────────────────────────────────
    # Keypoints / Pose
    # ─────────────────────────────────────────────────────────────
    "MSEHeatmapLoss",
    "AdaptiveWingLoss",
    "WingLoss",
    "SmoothWingLoss",
    "L1KeypointLoss",
    "SmoothL1KeypointLoss",
    "OKSLoss",
    "PoseLoss",
    "BoneLoss",
    "SymmetryLoss",
    "AssociativeEmbeddingLoss",
]
