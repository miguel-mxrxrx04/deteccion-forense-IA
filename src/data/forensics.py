"""
Forensic signal processing transforms (Harmonized 1:1 Native 64x64 Patch Scale):
1. Strict 1:1 Native Patch Extraction (`RandomCrop(64, 64)` / `CenterCrop(64, 64)` + 4-quadrant
   multi-patch extraction) with ZERO bilinear/bicubic resizing (reflect-padding only if < 64px).
2. 2D Fast Fourier Transform (FFT) centered (`fftshift`) log-magnitude spectrum extraction.
3. Azimuthal (radial) 1D power/log-magnitude roll-off profile (Corvi et al., ICASSP 2023 [8]).
4. Post-processing degradations (JPEG Q=90/75/50, 0.5x -> 1.0x rescaling, Gaussian blur)
   for forensic data augmentation and robustness stress-testing.
"""

from __future__ import annotations

import io
import random
from typing import List, Tuple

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

    def __init__(self, quality_range: Tuple[int, int] = (50, 95), p: float = 0.4) -> None:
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

    def __init__(self, sigma_range: Tuple[float, float] = (0.1, 1.2), p: float = 0.15) -> None:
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
    Simulate post-processing rescaling degradation (e.g. 0.5x -> 1.0x):
    downscales the native patch by `scale` and restores it back to `(w, h)`,
    acting as a spatial low-pass filter that destroys Nyquist-band forensic cues.
    """

    def __init__(self, scale: float, interpolation: int = Image.Resampling.BILINEAR) -> None:
        if not (0.1 <= scale <= 1.0):
            raise ValueError(f"Resize scale must be in [0.1, 1.0], got {scale}")
        self.scale = scale
        self.interpolation = interpolation

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        new_w = max(8, int(round(w * self.scale)))
        new_h = max(8, int(round(h * self.scale)))
        down = img.resize((new_w, new_h), resample=self.interpolation)
        return down.resize((w, h), resample=self.interpolation)


def reflect_pad_if_needed(img: Image.Image, min_size: int) -> Image.Image:
    """
    Ensure image has width >= min_size and height >= min_size WITHOUT any interpolation.
    Uses symmetric reflection padding (exact 1:1 pixel reflection) only in the rare case
    an input image is smaller than `min_size` (8 thumbnails out of 11,000 in ImageNet).
    """
    w, h = img.size
    if w >= min_size and h >= min_size:
        return img

    arr = np.asarray(img.convert("RGB"))
    pad_h = max(0, min_size - h)
    pad_w = max(0, min_size - w)
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    padded = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode="reflect")
    return Image.fromarray(padded, mode="RGB")


class ForensicCropOrResize:
    """
    Strict 1:1 Native Patch Extractor (NO Resize / NO Interpolation):
      - Train (`train=True`): `RandomCrop(size, size)` at native 1:1 pixel resolution.
      - Eval (`train=False`): `CenterCrop(size, size)` at native 1:1 pixel resolution.
      - Never applies bilinear/bicubic resizing; if an image is smaller than `size`,
        applies symmetric reflection padding (`reflect_pad_if_needed`) preserving native lattice.
    """

    def __init__(self, size: int = 64, train: bool = True, allow_random_crop: bool = True) -> None:
        self.size = int(size)
        self.train = train
        self.allow_random_crop = allow_random_crop

    def __call__(self, img: Image.Image) -> Image.Image:
        img = reflect_pad_if_needed(img, self.size)
        w, h = img.size
        if w == self.size and h == self.size:
            return img

        if self.train and self.allow_random_crop:
            left = random.randint(0, w - self.size)
            top = random.randint(0, h - self.size)
        else:
            left = (w - self.size) // 2
            top = (h - self.size) // 2
        return img.crop((left, top, left + self.size, top + self.size))


def extract_four_quadrant_patches(img: Image.Image, size: int = 64) -> List[Image.Image]:
    """
    Extract 4 native 1:1 `size x size` quadrant patches without any interpolation:
      - If `w >= 2*size` and `h >= 2*size`: splits the centered `(2*size, 2*size)` region into
        4 disjoint non-overlapping quadrants (TL, TR, BL, BR).
      - Otherwise: reflects if `< size` and takes the 4 corner `(size, size)` native crops.
    """
    img = reflect_pad_if_needed(img, size)
    w, h = img.size
    two_s = 2 * size
    if w >= two_s and h >= two_s:
        cx0 = (w - two_s) // 2
        cy0 = (h - two_s) // 2
        coords = [
            (cx0, cy0),
            (cx0 + size, cy0),
            (cx0, cy0 + size),
            (cx0 + size, cy0 + size),
        ]
    else:
        coords = [
            (0, 0),
            (w - size, 0),
            (0, h - size),
            (w - size, h - size),
        ]
    return [img.crop((x0, y0, x0 + size, y0 + size)) for (x0, y0) in coords]


def compute_fft_log_spectrum(
    image_tensor: torch.Tensor,
    eps: float = 1e-6,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Compute the centered 2D FFT log-magnitude spectrum (`fftshift`) per channel.

    Mathematical definition:
        F(u, v) = fftshift( FFT2_ortho( (I(x, y) - mu_I) * W_Hann(x, y) ) )
        S(u, v) = z_score( log( |F(u, v)| + eps ) )
    """
    single = image_tensor.ndim == 3
    x = image_tensor.unsqueeze(0) if single else image_tensor

    x_centered = x - x.mean(dim=(-2, -1), keepdim=True)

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
    Compute the 1D azimuthal (radial) average of a centered 2D log-magnitude/power spectrum.
    Maps 2D frequency coordinates (u, v) into concentric radial rings r = sqrt((u-cx)^2 + (v-cy)^2).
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
