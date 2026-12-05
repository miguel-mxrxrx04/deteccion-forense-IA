"""
Forensic signal processing transforms:
1. 2D Fast Fourier Transform (FFT) log-magnitude spectrum extraction.
2. Azimuthal (radial) 1D frequency profile for forensic spectral analysis (Corvi et al., ICASSP 2023).
3. Realistic post-processing degradations (JPEG compression, resizing, Gaussian blur)
   for forensic data augmentation and robustness stress-testing.
"""

from __future__ import annotations

import io
import random
from typing import Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter


def apply_jpeg_compression(img: Image.Image, quality: int) -> Image.Image:
    """Apply in-memory JPEG recompression at a specific quality factor Q in [1, 100]."""
    quality = int(max(1, min(100, quality)))
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=quality, subsampling="4:2:0")
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


class RandomJPEGCompression:
    """Forensic augmentation: randomly recompress PIL image with JPEG Q ~ U(q_min, q_max)."""

    def __init__(self, quality_range: Tuple[int, int] = (50, 95), p: float = 0.5) -> None:
        self.q_min, self.q_max = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            q = random.randint(self.q_min, self.q_max)
            return apply_jpeg_compression(img, q)
        return img


class FixedJPEGCompression:
    """Deterministic JPEG compression for evaluation stress tests."""

    def __init__(self, quality: int) -> None:
        self.quality = int(quality)

    def __call__(self, img: Image.Image) -> Image.Image:
        return apply_jpeg_compression(img, self.quality)


class RandomGaussianBlur:
    """Apply isotropic Gaussian blur with sigma sampled uniformly in [sigma_min, sigma_max]."""

    def __init__(self, sigma_range: Tuple[float, float] = (0.1, 1.5), p: float = 0.2) -> None:
        self.s_min, self.s_max = sigma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            sigma = random.uniform(self.s_min, self.s_max)
            return img.filter(ImageFilter.GaussianBlur(radius=sigma))
        return img


class FixedGaussianBlur:
    """Deterministic Gaussian blur for robustness evaluation."""

    def __init__(self, sigma: float) -> None:
        self.sigma = float(sigma)

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(radius=self.sigma))


class ResizeDegradation:
    """
    Simulate social media / platform downscaling followed by restoration to target size.
    Downscaling attenuates high-frequency forensic traces; testing under this degradation
    evaluates whether the detector relies on fragile pixel-level noise or structural traces.
    """

    def __init__(self, scale: float, interpolation: int = Image.Resampling.BILINEAR) -> None:
        if not (0.1 <= scale <= 1.0):
            raise ValueError(f"Resize scale must be in [0.1, 1.0], got {scale}")
        self.scale = scale
        self.interpolation = interpolation

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        new_w = max(16, int(round(w * self.scale)))
        new_h = max(16, int(round(h * self.scale)))
        down = img.resize((new_w, new_h), resample=self.interpolation)
        return down.resize((w, h), resample=self.interpolation)


class ForensicCropOrResize:
    """
    Forensic-aware spatial preparation:
    - If image >= target size: random crop (train) or center crop (eval) at native resolution
      so interpolation does NOT alter high-frequency spectral artifacts.
    - If image < target size: bicubic resize to target size.
    """

    def __init__(self, size: int = 256, train: bool = True, allow_random_crop: bool = True) -> None:
        self.size = size
        self.train = train
        self.allow_random_crop = allow_random_crop

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w >= self.size and h >= self.size:
            if self.train and self.allow_random_crop:
                left = random.randint(0, w - self.size)
                top = random.randint(0, h - self.size)
            else:
                left = (w - self.size) // 2
                top = (h - self.size) // 2
            return img.crop((left, top, left + self.size, top + self.size))

        # Small image (e.g., CIFAKE 32x32 or smaller aspect): resize cleanly
        return img.resize((self.size, self.size), resample=Image.Resampling.BICUBIC)


def compute_fft_log_spectrum(
    image_tensor: torch.Tensor,
    eps: float = 1e-6,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Compute the centered 2D FFT log-magnitude spectrum per channel.

    Mathematical definition:
        F(u, v) = sum_{x=0}^{H-1} sum_{y=0}^{W-1} I(x, y) * exp(-j 2*pi (ux/H + vy/W))
        S(u, v) = log( |fftshift(F(u, v))| + eps )

    Args:
        image_tensor: Float tensor of shape (C, H, W) or (B, C, H, W) in [0, 1].
        eps: Numerical stability constant inside log.
        normalize: If True, apply per-sample, per-channel z-score standardization so
            the network focuses on relative spectral energy distribution (high vs. low
            frequencies and periodic peaks) rather than global DC brightness.

    Returns:
        Log-magnitude spectrum tensor with the same shape as image_tensor.
    """
    single = image_tensor.ndim == 3
    x = image_tensor.unsqueeze(0) if single else image_tensor

    # Remove per-channel spatial mean (DC suppression) before FFT to reduce spectral leakage
    x_centered = x - x.mean(dim=(-2, -1), keepdim=True)

    # Apply 2D Hann window to suppress boundary discontinuity cross-artifacts in FFT
    h, w = x_centered.shape[-2], x_centered.shape[-1]
    win_h = torch.hann_window(h, device=x.device, dtype=x.dtype)
    win_w = torch.hann_window(w, device=x.device, dtype=x.dtype)
    window = torch.outer(win_h, win_w).view(1, 1, h, w)
    x_windowed = x_centered * window

    fft_complex = torch.fft.fft2(x_windowed, norm="ortho")
    fft_shifted = torch.fft.fftshift(fft_complex, dim=(-2, -1))
    magnitude = torch.abs(fft_shifted)
    log_spec = torch.log(magnitude + eps)

    if normalize:
        mean = log_spec.mean(dim=(-2, -1), keepdim=True)
        std = log_spec.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        log_spec = (log_spec - mean) / std

    return log_spec.squeeze(0) if single else log_spec


def compute_azimuthal_average(spectrum_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the 1D azimuthal (radial) average of a centered 2D magnitude/power spectrum.
    Maps 2D frequency coordinates (u, v) into concentric radial frequency rings r = sqrt(u^2 + v^2).

    Used to compare high-frequency roll-off between real photographs, GANs (periodic peaks),
    and Diffusion Models (characteristic high-frequency attenuation).

    Args:
        spectrum_2d: 2D numpy array of shape (H, W) with DC at the center.

    Returns:
        radii_norm: Normalized spatial frequency in [0, 1] (Nyquist frequency = 1.0).
        radial_profile: Mean spectral energy at each radial frequency bin.
    """
    h, w = spectrum_2d.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)

    max_radius = min(cx, cy)
    tbin = np.bincount(r.ravel(), weights=spectrum_2d.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = tbin[:max_radius] / np.maximum(nr[:max_radius], 1)
    radii_norm = np.linspace(0.0, 1.0, num=len(radial_profile))
    return radii_norm, radial_profile
