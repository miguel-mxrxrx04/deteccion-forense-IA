"""
Complete From-Scratch Forensic Detection Architectures for Comparative Ablation Study:
  - rgb_only        : Spatial RGB SE-ResNet with stride-1 stem (trained 100% from scratch)
  - srm_only        : 30-Filter SRM High-Pass Residual + SE-ResNet (trained 100% from scratch)
  - fft_only        : 2D FFT Log-Magnitude (`fftshift`) + 1D Azimuthal Radial Profile Net
  - forensic_fusion : Proposed Multi-Domain Gated Attention Fusion (RGB + 30-SRM + 2D/1D FFT)

All models enforce 100% from-scratch initialization (seed=42, zero pretrained backbones).
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .forensic_layers import (
    ForensicSEResNet,
    FrequencySpectrumCNN,
    GatedAttentionFusion,
    SRMFilterLayer,
    _init_weights_from_scratch,
)


class RGBOnlyNet(nn.Module):
    """Ablation M1 (`rgb_only`): Spatial RGB SE-ResNet trained from scratch with stride-1 stem."""

    def __init__(
        self,
        base_channels: int = 32,
        preserve_high_freq_stem: bool = True,
        embed_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.spatial = ForensicSEResNet(
            in_channels=3,
            base_channels=base_channels,
            preserve_high_freq_stem=preserve_high_freq_stem,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.classifier = nn.Linear(embed_dim, 1)
        _init_weights_from_scratch(self.classifier)
        self.modality_names = ["RGB"]

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.spatial.target_layer

    def get_spectral_gradcam_target_layer(self) -> nn.Module | None:
        return None

    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor | None = None,
        raw: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        h_rgb = self.spatial(rgb)
        logits = self.classifier(h_rgb).squeeze(-1)
        return {"logits": logits, "embedding": h_rgb}


class SRMOnlyNet(nn.Module):
    """Ablation M2 (`srm_only`): 30 canonical SRM high-pass filters + SE-ResNet from scratch."""

    def __init__(
        self,
        base_channels: int = 32,
        preserve_high_freq_stem: bool = True,
        embed_dim: int = 256,
        dropout: float = 0.3,
        clamp_value: float = 3.0,
    ) -> None:
        super().__init__()
        self.srm_filter = SRMFilterLayer(clamp_value=clamp_value)
        self.srm_encoder = ForensicSEResNet(
            in_channels=30,
            base_channels=base_channels,
            preserve_high_freq_stem=preserve_high_freq_stem,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.classifier = nn.Linear(embed_dim, 1)
        _init_weights_from_scratch(self.classifier)
        self.modality_names = ["SRM"]

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.srm_encoder.target_layer

    def get_spectral_gradcam_target_layer(self) -> nn.Module | None:
        return None

    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor | None = None,
        raw: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        src = raw if raw is not None else torch.sigmoid(rgb)
        srm_map = self.srm_filter(src)
        h_srm = self.srm_encoder(srm_map)
        logits = self.classifier(h_srm).squeeze(-1)
        return {"logits": logits, "embedding": h_srm}


class FFTOnlyNet(nn.Module):
    """Ablation M3 (`fft_only`): 2D FFT log-magnitude (`fftshift`) + 1D Azimuthal Radial Profile."""

    def __init__(
        self,
        embed_dim: int = 256,
        radial_bins: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.spectral = FrequencySpectrumCNN(
            in_channels=3,
            embed_dim=embed_dim,
            radial_bins=radial_bins,
            dropout=dropout,
        )
        self.classifier = nn.Linear(embed_dim, 1)
        _init_weights_from_scratch(self.classifier)
        self.modality_names = ["FFT"]

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.spectral.target_layer

    def get_spectral_gradcam_target_layer(self) -> nn.Module | None:
        return self.spectral.target_layer

    def forward(
        self,
        rgb: torch.Tensor | None,
        fft: torch.Tensor,
        raw: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        h_fft = self.spectral(fft)
        logits = self.classifier(h_fft).squeeze(-1)
        return {"logits": logits, "embedding": h_fft}


class ForensicFusionNet(nn.Module):
    """
    Proposed Architecture (`forensic_fusion`): From-Scratch Multi-Domain Gated Forensic Network.
    Combines:
      1. Spatial RGB Branch (SE-ResNet with stride-1 high-frequency preserving stem)
      2. 30-Filter SRM Noise Residual Branch (30 fixed high-pass kernels + SE-ResNet)
      3. Spectral Branch (2D FFT `fftshift` Radial-CoordConv CNN + 1D Azimuthal Radial Profile)

    Fused via GatedAttentionFusion, yielding per-sample modality gate weights [g_RGB, g_SRM, g_FFT].
    """

    def __init__(
        self,
        base_channels: int = 32,
        preserve_high_freq_stem: bool = True,
        use_srm_branch: bool = True,
        embed_dim: int = 256,
        radial_bins: int = 128,
        dropout: float = 0.3,
        srm_clamp: float = 3.0,
    ) -> None:
        super().__init__()
        self.use_srm_branch = use_srm_branch

        self.spatial = ForensicSEResNet(
            in_channels=3,
            base_channels=base_channels,
            preserve_high_freq_stem=preserve_high_freq_stem,
            embed_dim=embed_dim,
            dropout=dropout,
        )

        self.modality_names: List[str] = ["RGB"]
        if self.use_srm_branch:
            self.srm_filter = SRMFilterLayer(clamp_value=srm_clamp)
            self.srm_encoder = ForensicSEResNet(
                in_channels=30,
                base_channels=base_channels,
                preserve_high_freq_stem=preserve_high_freq_stem,
                embed_dim=embed_dim,
                dropout=dropout,
            )
            self.modality_names.append("SRM")

        self.spectral = FrequencySpectrumCNN(
            in_channels=3,
            embed_dim=embed_dim,
            radial_bins=radial_bins,
            dropout=dropout,
        )
        self.modality_names.append("FFT")

        self.fusion = GatedAttentionFusion(
            embed_dim=embed_dim,
            num_modalities=len(self.modality_names),
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(embed_dim // 2, 1),
        )
        _init_weights_from_scratch(self.classifier)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Target last SE-ResBlock of SRM branch (if active) or RGB spatial branch."""
        if self.use_srm_branch:
            return self.srm_encoder.target_layer
        return self.spatial.target_layer

    def get_spectral_gradcam_target_layer(self) -> nn.Module | None:
        """Target last SE-ResBlock of 2D FFT spectral stream."""
        return self.spectral.target_layer

    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
        raw: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        embeddings: List[torch.Tensor] = [self.spatial(rgb)]

        if self.use_srm_branch:
            src = raw if raw is not None else torch.sigmoid(rgb)
            srm_map = self.srm_filter(src)
            embeddings.append(self.srm_encoder(srm_map))

        embeddings.append(self.spectral(fft))

        fused, gates = self.fusion(embeddings)
        logits = self.classifier(fused).squeeze(-1)
        return {"logits": logits, "gates": gates, "embedding": fused}


# Alias for backward compatibility
RGBBaselineNet = RGBOnlyNet


class FocalBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross-Entropy / Focal Loss with optional label smoothing.
    """

    def __init__(self, gamma: float = 0.0, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0.0:
            smooth_targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        else:
            smooth_targets = targets

        bce = F.binary_cross_entropy_with_logits(logits, smooth_targets, reduction="none")
        if self.gamma > 0.0:
            probs = torch.sigmoid(logits)
            p_t = probs * smooth_targets + (1.0 - probs) * (1.0 - smooth_targets)
            focal_factor = (1.0 - p_t).clamp(min=1e-6) ** self.gamma
            return (focal_factor * bce).mean()
        return bce.mean()


ARCH_ALIASES = {
    "rgb_only": "rgb_only",
    "rgb_baseline": "rgb_only",
    "srm_only": "srm_only",
    "fft_only": "fft_only",
    "forensic_fusion": "forensic_fusion",
    "hybrid_fusion": "forensic_fusion",
}


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate from-scratch forensic model specified in config.yaml."""
    m_cfg = cfg["model"]
    raw_arch = m_cfg["architecture"].lower()
    if raw_arch not in ARCH_ALIASES:
        raise ValueError(
            f"Unknown model architecture '{raw_arch}'. Valid options: {list(ARCH_ALIASES.keys())}"
        )
    arch = ARCH_ALIASES[raw_arch]

    if bool(m_cfg.get("pretrained", False)):
        raise ValueError(
            "Project directive violated: pretrained backbones are forbidden (pretrained must be False)."
        )

    base_channels = int(m_cfg.get("base_channels", 32))
    embed_dim = int(m_cfg.get("fusion_embed_dim", 256))
    radial_bins = int(m_cfg.get("radial_bins", 128))
    dropout = float(m_cfg.get("dropout", 0.3))
    preserve_stem = bool(m_cfg.get("preserve_high_freq_stem", True))
    srm_clamp = float(m_cfg.get("srm_clamp", 3.0))

    if arch == "rgb_only":
        return RGBOnlyNet(
            base_channels=base_channels,
            preserve_high_freq_stem=preserve_stem,
            embed_dim=embed_dim,
            dropout=dropout,
        )
    if arch == "srm_only":
        return SRMOnlyNet(
            base_channels=base_channels,
            preserve_high_freq_stem=preserve_stem,
            embed_dim=embed_dim,
            dropout=dropout,
            clamp_value=srm_clamp,
        )
    if arch == "fft_only":
        return FFTOnlyNet(
            embed_dim=int(m_cfg.get("fft_embed_dim", embed_dim)),
            radial_bins=radial_bins,
            dropout=dropout,
        )
    if arch == "forensic_fusion":
        return ForensicFusionNet(
            base_channels=base_channels,
            preserve_high_freq_stem=preserve_stem,
            use_srm_branch=bool(m_cfg.get("use_srm_branch", True)),
            embed_dim=embed_dim,
            radial_bins=radial_bins,
            dropout=dropout,
            srm_clamp=srm_clamp,
        )
    raise ValueError(f"Unhandled architecture: {arch}")


def build_loss(cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate classification loss from config.yaml."""
    t_cfg = cfg["training"]
    loss_type = t_cfg.get("loss", "bce").lower()
    smoothing = float(t_cfg.get("label_smoothing", 0.0))
    gamma = float(t_cfg.get("focal_gamma", 2.0)) if loss_type == "focal" else 0.0
    return FocalBCEWithLogitsLoss(gamma=gamma, label_smoothing=smoothing)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total, trainable, and frozen parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
