"""
PyTorch Dataset and DataLoader factories for Forensic AI Image Detection
(Harmonized 1:1 Native 64x64 Patch Scale, Zero Pre-Resizing).

Provides:
  - Train: `RandomCrop(64, 64)` at 1:1 native pixel resolution + forensic augmentations.
  - Val / Test In-Domain: `CenterCrop(64, 64)` + optional 4-Quadrant Multi-Patch loader.
  - Post-Processing Degradation Stress Loaders (JPEG Q=90, Q=75, Q=50; Resize 0.5x -> 1.0x).
  - Zero-Shot Cross-Generator Loaders for Practice 2 (`data/cross_generator_p2/`, native 64x64).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .forensics import (
    FixedGaussianBlur,
    FixedJPEGCompression,
    ForensicCropOrResize,
    RandomGaussianBlur,
    RandomJPEGCompression,
    ResizeDegradation,
    compute_fft_log_spectrum,
    extract_four_quadrant_patches,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

ALIAS_MAP = {
    "real": 0,
    "0_real": 0,
    "nature": 0,
    "factual": 0,
    "real_celeba": 0,
    "ai": 1,
    "fake": 1,
    "1_fake": 1,
    "synthetic": 1,
    "artificial": 1,
    "fake_pix2pix": 1,
    "fake_diffusion": 1,
}


def _collect_samples(
    root_dir: Path,
    allowed_subdirs: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[Path, int]]:
    """
    Scan a split directory mapping real subfolders to 0 and AI/synthetic subfolders to 1.
    Supports deterministic balanced subsampling (`max_samples`) with `seed=42`.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset split directory does not exist: {root_dir}")

    allowed_lower = {s.lower() for s in allowed_subdirs} if allowed_subdirs is not None else None

    samples: List[Tuple[Path, int]] = []
    for subdir in sorted(root_dir.iterdir()):
        if not subdir.is_dir():
            continue
        key = subdir.name.lower()
        if allowed_lower is not None and key not in allowed_lower:
            continue
        if key not in ALIAS_MAP:
            continue
        label = ALIAS_MAP[key]
        for file_path in sorted(subdir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                samples.append((file_path, label))

    if not samples:
        raise RuntimeError(
            f"No valid images found under {root_dir} (allowed_subdirs={allowed_subdirs})."
        )

    if max_samples is not None and max_samples > 0 and len(samples) > max_samples:
        rng = np.random.default_rng(seed)
        reals = [s for s in samples if s[1] == 0]
        fakes = [s for s in samples if s[1] == 1]
        half = max(1, max_samples // 2)
        if reals and fakes:
            n_r = min(len(reals), half)
            n_f = min(len(fakes), max_samples - n_r)
            idx_r = rng.choice(len(reals), size=n_r, replace=False)
            idx_f = rng.choice(len(fakes), size=n_f, replace=False)
            samples = [reals[int(i)] for i in sorted(idx_r)] + [fakes[int(i)] for i in sorted(idx_f)]
        else:
            idx = rng.choice(len(samples), size=max_samples, replace=False)
            samples = [samples[int(i)] for i in sorted(idx)]

    return samples


class ForensicImageDataset(Dataset):
    """
    Single-patch 1:1 native forensic dataset returning:
      - rgb: Normalized RGB tensor (3, 64, 64)
      - fft: Centered 2D FFT log-magnitude spectrum (`fftshift`) (3, 64, 64)
      - raw: Unnormalized RGB tensor in [0, 1] (3, 64, 64) for the 30-filter SRM layer
      - label: Binary float target (0.0 = Real, 1.0 = AI-Generated)
      - path: Original file path
    """

    def __init__(
        self,
        root_dir: str | Path,
        image_size: int = 64,
        normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        pil_transform: Optional[Callable[[Image.Image], Image.Image]] = None,
        fft_eps: float = 1e-6,
        fft_normalize: bool = True,
        allowed_subdirs: Optional[Sequence[str]] = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.samples = _collect_samples(
            self.root_dir,
            allowed_subdirs=allowed_subdirs,
            max_samples=max_samples,
            seed=seed,
        )
        self.image_size = int(image_size)
        self.pil_transform = pil_transform
        self.fft_eps = fft_eps
        self.fft_normalize = fft_normalize

        self.to_tensor = transforms.ToTensor()
        self.normalize_rgb = transforms.Normalize(mean=normalize_mean, std=normalize_std)

    def __len__(self) -> int:
        return len(self.samples)

    def class_counts(self) -> Dict[str, int]:
        real_n = sum(1 for _, y in self.samples if y == 0)
        ai_n = len(self.samples) - real_n
        return {"real": real_n, "ai": ai_n}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.pil_transform is not None:
                img = self.pil_transform(img)

        raw_tensor = self.to_tensor(img)
        fft_tensor = compute_fft_log_spectrum(
            raw_tensor,
            eps=self.fft_eps,
            normalize=self.fft_normalize,
        )
        rgb_tensor = self.normalize_rgb(raw_tensor)

        return {
            "rgb": rgb_tensor,
            "fft": fft_tensor,
            "raw": raw_tensor,
            "label": torch.tensor(float(label), dtype=torch.float32),
            "path": str(path),
        }


class ForensicMultiPatchDataset(Dataset):
    """
    4-Quadrant Native Multi-Patch Evaluation Dataset (Zero Interpolation):
    Returns 4 disjoint native `size x size` quadrant tensors per image:
      - rgb: (4, 3, 64, 64)
      - fft: (4, 3, 64, 64)
      - raw: (4, 3, 64, 64)
    """

    def __init__(
        self,
        root_dir: str | Path,
        image_size: int = 64,
        normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        degradation: Optional[Callable[[Image.Image], Image.Image]] = None,
        fft_eps: float = 1e-6,
        fft_normalize: bool = True,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.samples = _collect_samples(self.root_dir, max_samples=max_samples, seed=seed)
        self.image_size = int(image_size)
        self.degradation = degradation
        self.fft_eps = fft_eps
        self.fft_normalize = fft_normalize

        self.to_tensor = transforms.ToTensor()
        self.normalize_rgb = transforms.Normalize(mean=normalize_mean, std=normalize_std)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            patches = extract_four_quadrant_patches(img, size=self.image_size)

        rgbs, ffts, raws = [], [], []
        for p in patches:
            if self.degradation is not None:
                p = self.degradation(p)
            raw_t = self.to_tensor(p)
            fft_t = compute_fft_log_spectrum(raw_t, eps=self.fft_eps, normalize=self.fft_normalize)
            rgb_t = self.normalize_rgb(raw_t)
            rgbs.append(rgb_t)
            ffts.append(fft_t)
            raws.append(raw_t)

        return {
            "rgb": torch.stack(rgbs, dim=0),
            "fft": torch.stack(ffts, dim=0),
            "raw": torch.stack(raws, dim=0),
            "label": torch.tensor(float(label), dtype=torch.float32),
            "path": str(path),
        }


def build_train_pil_transform(cfg: Dict[str, Any]) -> Callable[[Image.Image], Image.Image]:
    """Strict 1:1 RandomCrop(64, 64) + forensic-aware training augmentations (no Resize)."""
    data_cfg = cfg["data"]
    aug_cfg = data_cfg["augmentation"]
    size = int(data_cfg["image_size"])

    ops: List[Callable[[Image.Image], Image.Image]] = [
        ForensicCropOrResize(
            size=size, train=True, allow_random_crop=bool(aug_cfg.get("random_crop", True))
        ),
        transforms.RandomHorizontalFlip(p=float(aug_cfg.get("horizontal_flip_prob", 0.5))),
    ]

    if float(aug_cfg.get("gaussian_blur_prob", 0.0)) > 0:
        sigma_range = tuple(aug_cfg["gaussian_blur_sigma"])
        ops.append(RandomGaussianBlur(sigma_range=sigma_range, p=float(aug_cfg["gaussian_blur_prob"])))

    if float(aug_cfg.get("jpeg_prob", 0.0)) > 0:
        q_range = tuple(aug_cfg["jpeg_quality_range"])
        ops.append(RandomJPEGCompression(quality_range=q_range, p=float(aug_cfg["jpeg_prob"])))

    return transforms.Compose(ops)


def build_eval_pil_transform(
    cfg: Dict[str, Any],
    degradation: Optional[Callable[[Image.Image], Image.Image]] = None,
) -> Callable[[Image.Image], Image.Image]:
    """Deterministic 1:1 CenterCrop(64, 64) evaluation pipeline + optional post-processing stress test."""
    size = int(cfg["data"]["image_size"])
    ops: List[Callable[[Image.Image], Image.Image]] = [
        ForensicCropOrResize(size=size, train=False, allow_random_crop=False)
    ]
    if degradation is not None:
        ops.append(degradation)
    return transforms.Compose(ops)


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle and len(dataset) > batch_size,
        generator=generator if shuffle else None,
    )


def build_dataloaders(cfg: Dict[str, Any]) -> Dict[str, DataLoader]:
    """Construct train, val, and clean test 1:1 native 64x64 DataLoaders."""
    data_dir = Path(cfg["data"]["data_dir"])
    size = int(cfg["data"]["image_size"])
    mean = tuple(cfg["data"]["normalize_mean"])
    std = tuple(cfg["data"]["normalize_std"])
    fft_eps = float(cfg["data"]["forensics"]["fft_log_eps"])
    fft_norm = bool(cfg["data"]["forensics"]["fft_normalize"])

    batch_size = int(cfg["data"]["batch_size"])
    num_workers = int(cfg["experiment"]["num_workers"])
    pin_memory = bool(cfg["experiment"]["pin_memory"]) and torch.cuda.is_available()
    seed = int(cfg["experiment"]["seed"])

    smoke_cap = cfg["data"].get("max_samples_smoke")
    train_cap = int(smoke_cap) if smoke_cap is not None else None
    eval_cap = max(20, int(smoke_cap) // 2) if smoke_cap is not None else None

    train_ds = ForensicImageDataset(
        root_dir=data_dir / "train",
        image_size=size,
        normalize_mean=mean,
        normalize_std=std,
        pil_transform=build_train_pil_transform(cfg),
        fft_eps=fft_eps,
        fft_normalize=fft_norm,
        max_samples=train_cap,
        seed=seed,
    )
    val_ds = ForensicImageDataset(
        root_dir=data_dir / "val",
        image_size=size,
        normalize_mean=mean,
        normalize_std=std,
        pil_transform=build_eval_pil_transform(cfg),
        fft_eps=fft_eps,
        fft_normalize=fft_norm,
        max_samples=eval_cap,
        seed=seed,
    )
    test_ds = ForensicImageDataset(
        root_dir=data_dir / "test",
        image_size=size,
        normalize_mean=mean,
        normalize_std=std,
        pil_transform=build_eval_pil_transform(cfg),
        fft_eps=fft_eps,
        fft_normalize=fft_norm,
        max_samples=eval_cap,
        seed=seed,
    )

    return {
        "train": _make_loader(train_ds, batch_size, True, num_workers, pin_memory, seed),
        "val": _make_loader(val_ds, batch_size, False, num_workers, pin_memory, seed),
        "test": _make_loader(test_ds, batch_size, False, num_workers, pin_memory, seed),
    }


def build_multipatch_loader(
    cfg: Dict[str, Any],
    split: str = "test",
    degradation: Optional[Callable[[Image.Image], Image.Image]] = None,
) -> DataLoader:
    """Build 4-Quadrant Native Multi-Patch DataLoader for validation or test splits."""
    seed = int(cfg["experiment"]["seed"])
    smoke_cap = cfg["data"].get("max_samples_smoke")
    eval_cap = max(20, int(smoke_cap) // 2) if smoke_cap is not None else None

    ds = ForensicMultiPatchDataset(
        root_dir=Path(cfg["data"]["data_dir"]) / split,
        image_size=int(cfg["data"]["image_size"]),
        normalize_mean=tuple(cfg["data"]["normalize_mean"]),
        normalize_std=tuple(cfg["data"]["normalize_std"]),
        degradation=degradation,
        fft_eps=float(cfg["data"]["forensics"]["fft_log_eps"]),
        fft_normalize=bool(cfg["data"]["forensics"]["fft_normalize"]),
        max_samples=eval_cap,
        seed=seed,
    )
    return _make_loader(
        ds,
        batch_size=max(8, int(cfg["data"]["batch_size"]) // 2),
        shuffle=False,
        num_workers=int(cfg["experiment"]["num_workers"]),
        pin_memory=bool(cfg["experiment"]["pin_memory"]) and torch.cuda.is_available(),
        seed=seed,
    )


def build_degraded_loader(
    cfg: Dict[str, Any],
    degradation_type: str,
    param: float | int,
    split: str = "test",
) -> DataLoader:
    """Build an evaluation DataLoader with a specific stress-test degradation (jpeg, resize, blur)."""
    if degradation_type == "jpeg":
        deg: Callable[[Image.Image], Image.Image] = FixedJPEGCompression(int(param))
    elif degradation_type == "resize":
        deg = ResizeDegradation(float(param))
    elif degradation_type == "blur":
        deg = FixedGaussianBlur(float(param))
    else:
        raise ValueError(f"Unknown degradation type: {degradation_type}")

    seed = int(cfg["experiment"]["seed"])
    smoke_cap = cfg["data"].get("max_samples_smoke")
    eval_cap = max(20, int(smoke_cap) // 2) if smoke_cap is not None else None

    data_dir = Path(cfg["data"]["data_dir"]) / split
    ds = ForensicImageDataset(
        root_dir=data_dir,
        image_size=int(cfg["data"]["image_size"]),
        normalize_mean=tuple(cfg["data"]["normalize_mean"]),
        normalize_std=tuple(cfg["data"]["normalize_std"]),
        pil_transform=build_eval_pil_transform(cfg, degradation=deg),
        fft_eps=float(cfg["data"]["forensics"]["fft_log_eps"]),
        fft_normalize=bool(cfg["data"]["forensics"]["fft_normalize"]),
        max_samples=eval_cap,
        seed=seed,
    )
    return _make_loader(
        ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["experiment"]["num_workers"]),
        pin_memory=bool(cfg["experiment"]["pin_memory"]) and torch.cuda.is_available(),
        seed=seed,
    )


def build_ood_loader(
    cfg: Dict[str, Any],
    ood_dir: str | Path | None = None,
    allowed_subdirs: Optional[Sequence[str]] = None,
) -> Optional[DataLoader]:
    """Build DataLoader for zero-shot cross-generator OOD evaluation (native 64x64)."""
    target_dir = Path(ood_dir or cfg["data"].get("ood_test_dir", ""))
    if not target_dir.exists():
        return None

    try:
        ds = ForensicImageDataset(
            root_dir=target_dir,
            image_size=int(cfg["data"]["image_size"]),
            normalize_mean=tuple(cfg["data"]["normalize_mean"]),
            normalize_std=tuple(cfg["data"]["normalize_std"]),
            pil_transform=build_eval_pil_transform(cfg),
            fft_eps=float(cfg["data"]["forensics"]["fft_log_eps"]),
            fft_normalize=bool(cfg["data"]["forensics"]["fft_normalize"]),
            allowed_subdirs=allowed_subdirs,
            seed=int(cfg["experiment"]["seed"]),
        )
    except RuntimeError:
        return None

    return _make_loader(
        ds,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["experiment"]["num_workers"]),
        pin_memory=bool(cfg["experiment"]["pin_memory"]) and torch.cuda.is_available(),
        seed=int(cfg["experiment"]["seed"]),
    )


def build_ood_suite_loaders(
    cfg: Dict[str, Any],
    ood_dir: str | Path | None = None,
) -> Dict[str, DataLoader]:
    """
    Build combined and per-generator OOD DataLoaders for Practice 2 (`data/cross_generator_p2/`):
      - `OOD Cross-Gen (P2)` : `real_celeba` vs (`fake_pix2pix` + `fake_diffusion`)
      - `OOD Pix2Pix (cGAN)` : `real_celeba` vs `fake_pix2pix`
      - `OOD DDIM (Diff)`    : `real_celeba` vs `fake_diffusion`
    """
    target_dir = Path(ood_dir or cfg["data"].get("ood_test_dir", ""))
    suite: Dict[str, DataLoader] = {}
    if not target_dir.exists():
        return suite

    combined = build_ood_loader(cfg, ood_dir=target_dir)
    if combined is not None:
        suite["OOD Cross-Gen (P2)"] = combined

    if (target_dir / "real_celeba").exists():
        if (target_dir / "fake_pix2pix").exists():
            gan_loader = build_ood_loader(
                cfg, ood_dir=target_dir, allowed_subdirs=["real_celeba", "fake_pix2pix"]
            )
            if gan_loader is not None:
                suite["OOD Pix2Pix (cGAN)"] = gan_loader
        if (target_dir / "fake_diffusion").exists():
            diff_loader = build_ood_loader(
                cfg, ood_dir=target_dir, allowed_subdirs=["real_celeba", "fake_diffusion"]
            )
            if diff_loader is not None:
                suite["OOD DDIM (Diff)"] = diff_loader

    return suite
