"""
Extract Real and Synthetic Cross-Generator Evaluation Samples from Practice 2 Notebooks.

Parses the executed Jupyter notebooks in `practica2_ref/`:
  - `modelo-difusion-completo_2.ipynb` (Conditional DDIM Diffusion, v-prediction, trained from scratch)
  - `pix2pix_v4.ipynb` (SPADE-U-Net + Multiscale PatchGAN cGAN, trained from scratch)

Uses rectilinear subplot projection profiling (exploiting aligned multi-column subplot grids and
excluding text titles via horizontal occupancy filtering) to recover exact, border-free face tiles
and deduplicates across cells using normalized L1 perceptual distance.

Output structure (`data/cross_generator_p2/`):
  - `real_celeba/`     (Label 0: Real CelebAMask-HQ test/train photographs)
  - `fake_pix2pix/`    (Label 1: cGAN Pix2Pix synthetic faces)
  - `fake_diffusion/`  (Label 1: Conditional DDIM v-prediction synthetic faces)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

from src.utils import save_json, setup_logger


def _find_1d_runs(mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    """Return [start, end) intervals where mask is True with length >= min_len."""
    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for i, val in enumerate(mask):
        if val and not in_run:
            in_run = True
            start = i
        elif not val and in_run:
            if i - start >= min_len:
                runs.append((start, i))
            in_run = False
    if in_run and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def extract_subplot_grid(
    fig_rgb: np.ndarray,
    expected_rows: int,
    expected_cols: int,
) -> List[List[np.ndarray]]:
    """
    Recover exact [row][col] image tiles from a Matplotlib RGB figure with `axis("off")`.
    """
    # Non-white foreground mask (background is pure white [255, 255, 255])
    non_white = np.any(fig_rgb < 252, axis=-1)  # (H, W)

    # Row occupancy fraction across width: image rows occupy >45% of figure width,
    # whereas titles/suptitles occupy <20% of figure width.
    row_occ = non_white.mean(axis=1)
    y_runs = _find_1d_runs(row_occ > 0.35, min_len=60)
    if len(y_runs) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} subplot rows, detected {len(y_runs)}: {y_runs}"
        )

    # Restrict vertical mask to detected image rows ONLY (completely removes titles!)
    band_mask = np.zeros_like(non_white)
    for y0, y1 in y_runs:
        band_mask[y0:y1, :] = non_white[y0:y1, :]

    col_occ = band_mask.mean(axis=0)
    x_runs = _find_1d_runs(col_occ > 0.15, min_len=60)
    if len(x_runs) != expected_cols:
        raise RuntimeError(
            f"Expected {expected_cols} subplot cols, detected {len(x_runs)}: {x_runs}"
        )

    grid: List[List[np.ndarray]] = []
    for y0, y1 in y_runs:
        row_tiles: List[np.ndarray] = []
        for x0, x1 in x_runs:
            tile = fig_rgb[y0:y1, x0:x1].copy()
            row_tiles.append(tile)
        grid.append(row_tiles)
    return grid


def _load_cell_png(nb: dict, cell_idx: int, png_idx: int = 0) -> np.ndarray:
    cell = nb["cells"][cell_idx]
    pngs: List[bytes] = []
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "image/png" in data:
            b64 = data["image/png"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            pngs.append(base64.b64decode(b64))
    if png_idx >= len(pngs):
        raise IndexError(f"Cell {cell_idx} has {len(pngs)} PNGs, requested index {png_idx}")
    with Image.open(io.BytesIO(pngs[png_idx])) as im:
        return np.asarray(im.convert("RGB"))


class TileCollector:
    """Collects face tiles per class while rejecting exact or near-duplicate renders."""

    def __init__(self, dedup_l1_threshold: float = 3.0) -> None:
        self.dedup_l1_threshold = dedup_l1_threshold
        self.buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, str]]] = {
            "real_celeba": [],
            "fake_pix2pix": [],
            "fake_diffusion": [],
        }

    def add(self, cls_name: str, tile: np.ndarray, source_tag: str) -> bool:
        # Downsample signature to 64x64 (native CelebAMask-HQ P2 resolution) for deduplication
        sig = np.asarray(
            Image.fromarray(tile).resize((64, 64), resample=Image.Resampling.BOX),
            dtype=np.float32,
        )
        for _, existing_sig, _ in self.buckets[cls_name]:
            if np.mean(np.abs(sig - existing_sig)) < self.dedup_l1_threshold:
                return False
        self.buckets[cls_name].append((tile, sig, source_tag))
        return True


def extract_practice2_dataset(
    ref_dir: Path = Path("practica2_ref"),
    output_dir: Path = Path("data/cross_generator_p2"),
    save_native_64: bool = False,
) -> Dict[str, int]:
    logger = setup_logger("extract_p2")
    diff_nb_path = ref_dir / "modelo-difusion-completo_2.ipynb"
    gan_nb_path = ref_dir / "pix2pix_v4.ipynb"

    if not diff_nb_path.exists() or not gan_nb_path.exists():
        raise FileNotFoundError(f"Practice 2 notebooks not found in {ref_dir}")

    diff_nb = json.loads(diff_nb_path.read_text(encoding="utf-8"))
    gan_nb = json.loads(gan_nb_path.read_text(encoding="utf-8"))

    collector = TileCollector(dedup_l1_threshold=3.5)

    # 1. Diffusion Notebook (`modelo-difusion-completo_2.ipynb`)
    # Cell 30: 3x8 test grid -> Row 1: fake_diffusion (8), Row 2: real_celeba (8)
    g30 = extract_subplot_grid(_load_cell_png(diff_nb, 30), expected_rows=3, expected_cols=8)
    for c in range(8):
        collector.add("fake_diffusion", g30[1][c], f"diff_cell30_col{c}")
        collector.add("real_celeba", g30[2][c], f"diff_cell30_real_col{c}")

    # Cell 32: 1x7 diversity grid -> Cols 1..6: fake_diffusion (6 seeds)
    g32 = extract_subplot_grid(_load_cell_png(diff_nb, 32), expected_rows=1, expected_cols=7)
    for c in range(1, 7):
        collector.add("fake_diffusion", g32[0][c], f"diff_cell32_seed{c}")

    # Cell 34: 6x8 random test masks -> 48 fake_diffusion samples
    g34 = extract_subplot_grid(_load_cell_png(diff_nb, 34), expected_rows=6, expected_cols=8)
    for r in range(6):
        for c in range(8):
            collector.add("fake_diffusion", g34[r][c], f"diff_cell34_r{r}_c{c}")

    # Cell 35: 3x8 selected test examples -> Row 1: fake_diffusion, Row 2: real_celeba (8)
    g35 = extract_subplot_grid(_load_cell_png(diff_nb, 35), expected_rows=3, expected_cols=8)
    for c in range(8):
        collector.add("fake_diffusion", g35[1][c], f"diff_cell35_col{c}")
        collector.add("real_celeba", g35[2][c], f"diff_cell35_real_col{c}")

    # Cell 11: 2x6 real CelebA batch -> Row 1: real_celeba (6)
    g11 = extract_subplot_grid(_load_cell_png(diff_nb, 11), expected_rows=2, expected_cols=6)
    for c in range(6):
        collector.add("real_celeba", g11[1][c], f"diff_cell11_real_col{c}")

    # 2. Pix2Pix cGAN Notebook (`pix2pix_v4.ipynb`)
    # Cell 26: 3x8 test grid -> Row 1: fake_pix2pix (8), Row 2: real_celeba (8)
    p26 = extract_subplot_grid(_load_cell_png(gan_nb, 26), expected_rows=3, expected_cols=8)
    for c in range(8):
        collector.add("fake_pix2pix", p26[1][c], f"gan_cell26_col{c}")
        collector.add("real_celeba", p26[2][c], f"gan_cell26_real_col{c}")

    # Cell 27: 4x6 mask-editing test grid -> Row 1: orig fake_pix2pix (6), Row 3: edited fake_pix2pix (6)
    p27 = extract_subplot_grid(_load_cell_png(gan_nb, 27), expected_rows=4, expected_cols=6)
    for c in range(6):
        collector.add("fake_pix2pix", p27[1][c], f"gan_cell27_orig_col{c}")
        collector.add("fake_pix2pix", p27[3][c], f"gan_cell27_edit_col{c}")

    # Cell 5: 2x6 real CelebA batch -> Row 1: real_celeba (6)
    p5 = extract_subplot_grid(_load_cell_png(gan_nb, 5), expected_rows=2, expected_cols=6)
    for c in range(6):
        collector.add("real_celeba", p5[1][c], f"gan_cell5_real_col{c}")

    # Cell 21 (final epoch progress PNG): 3x4 -> Row 1: fake_pix2pix (4)
    n_cell21_pngs = sum(
        1 for out in gan_nb["cells"][21].get("outputs", []) if "image/png" in out.get("data", {})
    )
    if n_cell21_pngs > 0:
        p21 = extract_subplot_grid(
            _load_cell_png(gan_nb, 21, png_idx=n_cell21_pngs - 1), expected_rows=3, expected_cols=4
        )
        for c in range(4):
            collector.add("fake_pix2pix", p21[1][c], f"gan_cell21_col{c}")

    # Save lossless PNGs
    counts: Dict[str, int] = {}
    manifest: Dict[str, Sequence[str]] = {}
    for cls_name, items in collector.buckets.items():
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for existing in cls_dir.glob("*.png"):
            existing.unlink()

        tags: List[str] = []
        for idx, (tile, sig_64, tag) in enumerate(items):
            arr = sig_64.round().clip(0, 255).astype(np.uint8) if save_native_64 else tile
            out_path = cls_dir / f"{cls_name}_{idx:03d}_{tag}.png"
            Image.fromarray(arr, mode="RGB").save(out_path, format="PNG")
            tags.append(out_path.name)

        counts[cls_name] = len(items)
        manifest[cls_name] = tags
        logger.info(f"Saved {len(items):3d} deduplicated lossless PNGs -> {cls_dir}")

    save_json(
        {
            "counts": counts,
            "total_images": int(sum(counts.values())),
            "sources": [str(diff_nb_path), str(gan_nb_path)],
            "files": manifest,
        },
        output_dir / "manifest.json",
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Cross-Generator Practice 2 Dataset.")
    parser.add_argument("--ref-dir", type=str, default="practica2_ref")
    parser.add_argument("--output-dir", type=str, default="data/cross_generator_p2")
    parser.add_argument(
        "--native-64",
        action="store_true",
        help="Downsample extracted Matplotlib tiles back to native 64x64 generator resolution.",
    )
    args = parser.parse_args()
    extract_practice2_dataset(
        ref_dir=Path(args.ref_dir),
        output_dir=Path(args.output_dir),
        save_native_64=args.native_64,
    )


if __name__ == "__main__":
    main()
