"""
Forensic Feature Extraction Layers and From-Scratch Modality Encoders.

All neural encoders are trained 100% from scratch (random Kaiming initialization, seed=42,
zero pretrained backbones) to guarantee that classification relies strictly on physical and
statistical generative traces rather than ImageNet semantic biases.

Mathematical foundations:
1. SRMFilterLayer (Fridrich & Kodovský, IEEE TIFS 2012; Zhou et al., CVPR 2018):
   Complete bank of 30 canonical 5x5 zero-sum high-pass noise residual filters
   (1st-order, 2nd-order, 3rd-order directional, SQUARE 3x3/5x5, EDGE 3x3/5x5)
   with Truncated Linear Unit (TLU) clamping (+/- tau) to suppress semantic edges
   and isolate camera PRNU noise vs. generative decoder smoothness/grid artifacts.
2. ForensicSEResNet (Spatial & SRM Residual Encoder):
   No-downsampling stride-1 stem (Gragnaniello et al., 2021; Corvi et al., ICASSP 2023 [8])
   followed by Residual Blocks equipped with Squeeze-and-Excitation (SE) channel attention
   (Hu et al., CVPR 2018) and dual-moment (Mean + Std) global pooling.
3. SpectralForensicBranch (2D FFT Log-Magnitude + 1D Azimuthal Radial Profile):
   Combines (a) a Radial-CoordConv SE-CNN over centered 2D FFT log-magnitude spectra
   (capturing anisotropic GAN upsampling peaks) with (b) a differentiable GPU-vectorized
   1D Azimuthal Radial Decay Descriptor (mean & std across concentric frequency rings r)
   capturing isotropic 1/f^alpha power-law deviations and diffusion high-frequency roll-off.
4. GatedAttentionFusion:
   Computes per-sample modality weights g = Softmax(MLP([h_1; ...; h_K])) so the detector
   dynamically shifts trust across Spatial RGB, 30-SRM Residuals, and Spectral cues under
   post-processing degradations such as JPEG compression and resizing.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_30_srm_kernels() -> np.ndarray:
    """
    Construct the canonical 30 zero-sum 5x5 Spatial Rich Model (SRM) high-pass kernels
    following Fridrich & Kodovský (IEEE TIFS, 2012):
      -  8 x 1st-order directional differences (q = 1)
      -  4 x 2nd-order linear directional residuals (q = 2)
      -  8 x 3rd-order directional residuals (q = 3)
      -  2 x isotropic SQUARE residuals (3x3 q=4, 5x5 q=12)
      -  4 x oriented EDGE 3x3 residuals (N, E, S, W; q = 4)
      -  4 x oriented EDGE 5x5 residuals (N, E, S, W; q = 12)
    Total = 30 filters of shape (30, 5, 5), each satisfying sum_{i,j} K[m, i, j] == 0.
    """
    kernels: List[np.ndarray] = []

    # 8 compass offsets (dr, dc) from center (2, 2)
    directions_8 = [
        (-1, 0),   # N
        (-1, 1),   # NE
        (0, 1),    # E
        (1, 1),    # SE
        (1, 0),    # S
        (1, -1),   # SW
        (0, -1),   # W
        (-1, -1),  # NW
    ]

    # 1) 8 x 1st-order residuals: [-1 at center, +1 at neighbor], q = 1
    for dr, dc in directions_8:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -1.0
        k[2 + dr, 2 + dc] = 1.0
        kernels.append(k / 1.0)

    # 2) 4 x 2nd-order symmetric central residuals: [+1, -2, +1] -> [-1, +2, -1]/2, q = 2
    directions_4 = [(0, 1), (1, 0), (1, 1), (1, -1)]  # H, V, Diag, Anti-Diag
    for dr, dc in directions_4:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2 - dr, 2 - dc] = -1.0
        k[2, 2] = 2.0
        k[2 + dr, 2 + dc] = -1.0
        kernels.append(k / 2.0)

    # 3) 8 x 3rd-order directional residuals: [+1 at -d, -3 at 0, +3 at +d, -1 at +2d], q = 3
    for dr, dc in directions_8:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2 - dr, 2 - dc] = 1.0
        k[2, 2] = -3.0
        k[2 + dr, 2 + dc] = 3.0
        k[2 + 2 * dr, 2 + 2 * dc] = -1.0
        kernels.append(k / 3.0)

    # 4) SQUARE 3x3 (q = 4) and SQUARE 5x5 (q = 12)
    sq3 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 4.0
    kernels.append(sq3)

    sq5 = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0
    kernels.append(sq5)

    # 5) 4 x EDGE 3x3 (rotations 0, 90, 180, 270 deg), q = 4
    edge3_base = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 4.0
    for rot in range(4):
        kernels.append(np.rot90(edge3_base, k=rot).copy())

    # 6) 4 x EDGE 5x5 (rotations 0, 90, 180, 270 deg), q = 12
    edge5_base = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 12.0
    for rot in range(4):
        kernels.append(np.rot90(edge5_base, k=rot).copy())

    bank = np.stack(kernels, axis=0)  # (30, 5, 5)
    assert bank.shape == (30, 5, 5), f"Expected (30, 5, 5), got {bank.shape}"
    assert np.allclose(bank.sum(axis=(1, 2)), 0.0, atol=1e-6), "All 30 SRM filters must be zero-sum"
    return bank


class SRMFilterLayer(nn.Module):
    """
    Fixed (non-trainable) 30-filter Spatial Rich Model (SRM) high-pass residual extractor.
    Projects an unnormalized RGB tensor in [0, 1] of shape (B, 3, H, W) onto 30 canonical
    noise-residual maps (B, 30, H, W) using ITU-R BT.601 luminance weighting across RGB
    followed by Truncated Linear Unit (TLU) clamping at +/- clamp_value.
    """

    def __init__(self, clamp_value: float = 3.0) -> None:
        super().__init__()
        self.clamp_value = float(clamp_value)
        self.num_filters = 30

        bank_2d = build_30_srm_kernels()  # (30, 5, 5)
        # Weight RGB channels by luminance [0.299, 0.587, 0.114] so sum of weights = 1.0
        # while preserving full cross-channel spatial pixel relationships
        luma = np.array([0.299, 0.587, 0.114], dtype=np.float32).reshape(1, 3, 1, 1)
        weights_3d = bank_2d[:, None, :, :] * luma  # (30, 3, 5, 5)

        self.conv = nn.Conv2d(
            in_channels=3,
            out_channels=self.num_filters,
            kernel_size=5,
            stride=1,
            padding=2,
            padding_mode="reflect",
            bias=False,
        )
        self.conv.weight.data.copy_(torch.from_numpy(weights_3d))
        for param in self.conv.parameters():
            param.requires_grad = False

    def forward(self, raw_rgb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_rgb: Unnormalized float tensor in [0, 1] of shape (B, 3, H, W).
        Returns:
            Truncated SRM noise residual tensor of shape (B, 30, H, W) in [-1, 1].
        """
        residuals = self.conv(raw_rgb * 255.0)
        return torch.clamp(residuals, min=-self.clamp_value, max=self.clamp_value) / self.clamp_value


class SqueezeExcitation2d(nn.Module):
    """
    Squeeze-and-Excitation (SE) channel attention block (Hu et al., CVPR 2018).
    Dynamically recalibrates feature channels (critical for weighting which of the 30 SRM
    high-pass filters carry discriminative artifacts for a given generator or JPEG level).
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(channels, hidden, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class SEResidualBlock(nn.Module):
    """
    2D Residual Block with Squeeze-and-Excitation channel attention, trained from scratch.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, se_reduction: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation2d(out_channels, reduction=se_reduction)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


def _init_weights_from_scratch(module: nn.Module) -> None:
    """Deterministic Kaiming/Xavier initialization from scratch (zero pretrained weights)."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv1d)):
            if m.weight.requires_grad:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None and m.bias.requires_grad:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
            if m.weight is not None and m.weight.requires_grad:
                nn.init.ones_(m.weight)
            if m.bias is not None and m.bias.requires_grad:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            if m.weight.requires_grad:
                nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None and m.bias.requires_grad:
                nn.init.zeros_(m.bias)


class ForensicSEResNet(nn.Module):
    """
    From-Scratch Forensic Residual Network with Squeeze-and-Excitation (SE) Attention.

    Key forensic properties (Corvi et al., ICASSP 2023 [8]; Gragnaniello et al., 2021):
      - No-downsampling stem (stride=1, no initial max-pooling) when preserve_high_freq_stem=True,
        preserving Nyquist-band diffusion decoder & GAN checkerboard traces at native resolution.
      - SE channel recalibration in every residual stage.
      - Dual-statistic global pooling (Global Average + Global Std-Dev) capturing both mean
        activation intensity and spatial noise variance across the feature map.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        preserve_high_freq_stem: bool = True,
        embed_dim: int = 256,
        dropout: float = 0.3,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        stem_stride = 1 if preserve_high_freq_stem else 2
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            SEResidualBlock(c1, c1, stride=1, se_reduction=se_reduction),
            SEResidualBlock(c1, c1, stride=1, se_reduction=se_reduction),
        )
        self.stage2 = nn.Sequential(
            SEResidualBlock(c1, c2, stride=2, se_reduction=se_reduction),
            SEResidualBlock(c2, c2, stride=1, se_reduction=se_reduction),
        )
        self.stage3 = nn.Sequential(
            SEResidualBlock(c2, c3, stride=2, se_reduction=se_reduction),
            SEResidualBlock(c3, c3, stride=1, se_reduction=se_reduction),
        )
        self.stage4 = nn.Sequential(
            SEResidualBlock(c3, c4, stride=2, se_reduction=se_reduction),
            SEResidualBlock(c4, c4, stride=1, se_reduction=se_reduction),
        )
        self.target_layer = self.stage4[-1]

        # Dual-moment pooling: GAP (1st moment) + Spatial Std (2nd central moment)
        self.projection = nn.Sequential(
            nn.Linear(c4 * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = embed_dim
        _init_weights_from_scratch(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        feat = self.stage4(x)

        gap = feat.mean(dim=(-2, -1))
        std = torch.sqrt(feat.var(dim=(-2, -1), unbiased=False) + 1e-6)
        pooled = torch.cat([gap, std], dim=1)
        return self.projection(pooled)


# Alias kept for clean modular compatibility
SpatialBackbone = ForensicSEResNet


class AzimuthalRadialDescriptor(nn.Module):
    """
    GPU-vectorized, differentiable 1D Azimuthal (Radial) Spectral Profile Extractor & Encoder.

    Given a centered (`fftshift`) 2D log-magnitude spectrum S(u, v) of shape (B, C, H, W),
    partitions the 2D frequency plane into R concentric rings Omega_r around DC (H//2, W//2):
        mu_c(r)    = (1 / |Omega_r|) * sum_{(u,v) in Omega_r} S_c(u, v)      [isotropic radial roll-off]
        sigma_c(r) = sqrt( (1 / |Omega_r|) * sum (S_c(u,v) - mu_c(r))^2 )   [azimuthal anisotropy / peaks]

    Processes the resulting (B, 2*C, R_bins) 1D radial profile with a 1D Conv + MLP network.
    """

    def __init__(self, in_channels: int = 3, num_bins: int = 128, out_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_bins = num_bins
        self._cached_hw: Tuple[int, int] = (0, 0)
        self.register_buffer("_ring_matrix", torch.empty(0), persistent=False)

        # Input channels to 1D conv: per RGB channel [radial_mean, radial_std] + 1 normalized radius coord
        c_1d = in_channels * 2 + 1
        self.conv1d = nn.Sequential(
            nn.Conv1d(c_1d, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = out_dim
        _init_weights_from_scratch(self)

    def _get_ring_matrix(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build normalized (H*W, eff_bins) ring-membership matrix with zero empty bins."""
        if self._cached_hw != (h, w) or self._ring_matrix.device != device or self._ring_matrix.dtype != dtype:
            cy, cx = h // 2, w // 2
            eff_bins = min(self.num_bins, max(8, min(cx, cy)))
            yy, xx = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float32),
                torch.arange(w, device=device, dtype=torch.float32),
                indexing="ij",
            )
            max_r = float(min(cx, cy))
            r_norm = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(max_r, 1.0)
            bin_idx = torch.clamp((r_norm * (eff_bins - 1)).long(), 0, eff_bins - 1).view(-1)

            one_hot = F.one_hot(bin_idx, num_classes=eff_bins).to(dtype=torch.float32)  # (H*W, eff_bins)
            counts = one_hot.sum(dim=0, keepdim=True).clamp(min=1.0)
            ring_mat = (one_hot / counts).to(dtype=dtype)
            self._ring_matrix = ring_mat
            self._cached_hw = (h, w)
        return self._ring_matrix

    def extract_profile(self, fft_spec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (radial_mean, radial_std) each of shape (B, C, num_bins)."""
        b, c, h, w = fft_spec.shape
        ring_mat = self._get_ring_matrix(h, w, fft_spec.device, fft_spec.dtype)  # (H*W, R)
        flat = fft_spec.reshape(b, c, h * w)
        radial_mean = torch.matmul(flat, ring_mat)  # (B, C, R)
        radial_sq_mean = torch.matmul(flat * flat, ring_mat)
        radial_var = torch.clamp(radial_sq_mean - radial_mean * radial_mean, min=0.0)
        radial_std = torch.sqrt(radial_var + 1e-6)
        return radial_mean, radial_std

    def forward(self, fft_spec: torch.Tensor) -> torch.Tensor:
        radial_mean, radial_std = self.extract_profile(fft_spec)  # (B, C, R) each
        b, _, r_bins = radial_mean.shape
        freq_coord = torch.linspace(0.0, 1.0, steps=r_bins, device=fft_spec.device, dtype=fft_spec.dtype)
        freq_coord = freq_coord.view(1, 1, r_bins).expand(b, 1, r_bins)

        feat_1d = torch.cat([radial_mean, radial_std, freq_coord], dim=1)  # (B, 2C+1, R)
        h_1d = self.conv1d(feat_1d)
        pooled = torch.cat([h_1d.mean(dim=-1), h_1d.amax(dim=-1)], dim=1)
        return self.head(pooled)


class FrequencySpectrumCNN(nn.Module):
    """
    Hybrid 2D + 1D Spectral Forensic Branch trained 100% from scratch:
      1. 2D FFT Log-Magnitude (`fftshift`) CNN with Radial CoordConv + SE blocks
         (detects localized periodic peaks and directional upsampling artifacts).
      2. 1D Azimuthal Radial Profile Descriptor (`AzimuthalRadialDescriptor`)
         (models isotropic radial power-law decay and diffusion high-frequency roll-off).
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 256,
        radial_bins: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        # +1 channel for explicit normalized radial coordinate r(u, v) in [0, 1]
        c_in = in_channels + 1

        # Stride-1 first stage preserves 1-bin periodic GAN/VAE frequency spikes on 64x64 spectra
        # and maintains an 8x8 spatial resolution at stage4 for crisp Spectral Grad-CAM.
        self.stage1 = SEResidualBlock(c_in, 32, stride=1)
        self.stage2 = SEResidualBlock(32, 64, stride=2)
        self.stage3 = SEResidualBlock(64, 128, stride=2)
        self.stage4 = SEResidualBlock(128, 256, stride=2)
        self.target_layer = self.stage4

        self.azimuthal_branch = AzimuthalRadialDescriptor(
            in_channels=in_channels,
            num_bins=radial_bins,
            out_dim=128,
            dropout=dropout * 0.7,
        )

        # 2D AvgPool (256) + 2D MaxPool (256) + 1D Azimuthal Descriptor (128) = 640
        self.projection = nn.Sequential(
            nn.Linear(256 * 2 + 128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_dim = embed_dim
        _init_weights_from_scratch(self)

    @staticmethod
    def _radial_coord_map(batch_size: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        radius = torch.sqrt(grid_x**2 + grid_y**2) / float(np.sqrt(2.0))
        return radius.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, h, w)

    def forward(self, fft_spec: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fft_spec.shape
        radial_map = self._radial_coord_map(b, h, w, fft_spec.device, fft_spec.dtype)
        x_2d = torch.cat([fft_spec, radial_map], dim=1)

        x_2d = self.stage1(x_2d)
        x_2d = self.stage2(x_2d)
        x_2d = self.stage3(x_2d)
        x_2d = self.stage4(x_2d)

        avg_2d = x_2d.mean(dim=(-2, -1))
        max_2d = x_2d.amax(dim=(-2, -1))
        h_1d = self.azimuthal_branch(fft_spec)

        combined = torch.cat([avg_2d, max_2d, h_1d], dim=1)
        return self.projection(combined)


class LightweightForensicAE(nn.Module):
    """
    Optional Lightweight Convolutional Autoencoder for reconstruction residual studies:
        R(x) = |x - AE(x)|
    Trained strictly from scratch on real images when enabled.
    """

    def __init__(self, latent_channels: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, latent_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        _init_weights_from_scratch(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    @torch.no_grad()
    def reconstruction_residual(self, x: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - self.forward(x))


class GatedAttentionFusion(nn.Module):
    """
    Adaptive Gated Multimodal Fusion across K forensic embeddings (RGB, SRM, FFT).

    Given embeddings {h_1, ..., h_K} each in R^D:
        g = Softmax(W_2 * GELU(W_1 * [h_1; ...; h_K])) in Delta^{K-1}
        h_weighted = sum_{k=1}^K g_k * h_k
        h_fused = Proj([h_weighted; h_1; ...; h_K])
    """

    def __init__(self, embed_dim: int, num_modalities: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        concat_dim = embed_dim * num_modalities

        self.gate_network = nn.Sequential(
            nn.Linear(concat_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(embed_dim // 2, num_modalities),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(embed_dim + concat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        _init_weights_from_scratch(self)

    def forward(self, embeddings: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(embeddings) != self.num_modalities:
            raise ValueError(f"Expected {self.num_modalities} embeddings, got {len(embeddings)}")

        concat = torch.cat(embeddings, dim=1)
        gates = F.softmax(self.gate_network(concat), dim=-1)

        stacked = torch.stack(embeddings, dim=1)
        weighted = torch.sum(stacked * gates.unsqueeze(-1), dim=1)

        fused = self.fusion_proj(torch.cat([weighted, concat], dim=1))
        return fused, gates
