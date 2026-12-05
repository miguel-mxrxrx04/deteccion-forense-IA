"""
Modular forensic layers and from-scratch neural architectures for synthetic image detection.
"""

from .architectures import (
    ARCH_ALIASES,
    FFTOnlyNet,
    FocalBCEWithLogitsLoss,
    ForensicFusionNet,
    RGBBaselineNet,
    RGBOnlyNet,
    SRMOnlyNet,
    build_loss,
    build_model,
    count_parameters,
)
from .forensic_layers import (
    AzimuthalRadialDescriptor,
    ForensicSEResNet,
    FrequencySpectrumCNN,
    GatedAttentionFusion,
    LightweightForensicAE,
    SEResidualBlock,
    SRMFilterLayer,
    SpatialBackbone,
    SqueezeExcitation2d,
    build_30_srm_kernels,
)

__all__ = [
    "ARCH_ALIASES",
    "build_30_srm_kernels",
    "SRMFilterLayer",
    "SqueezeExcitation2d",
    "SEResidualBlock",
    "ForensicSEResNet",
    "SpatialBackbone",
    "AzimuthalRadialDescriptor",
    "FrequencySpectrumCNN",
    "LightweightForensicAE",
    "GatedAttentionFusion",
    "RGBOnlyNet",
    "RGBBaselineNet",
    "SRMOnlyNet",
    "FFTOnlyNet",
    "ForensicFusionNet",
    "FocalBCEWithLogitsLoss",
    "build_model",
    "build_loss",
    "count_parameters",
]
