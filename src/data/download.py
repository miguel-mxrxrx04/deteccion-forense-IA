"""
Stratified Streaming Dataset Downloader (Hugging Face) & Forensic Dataset Preparation.

Primary benchmark (`nebula/GenImage-arrow`, config `sd14`, `streaming=True`, `seed=42`):
  - Train:      8,000 images (4,000 `real` / 4,000 `ai`)
  - Validation: 1,500 images (  750 `real` /   750 `ai`)
  - Test:       1,500 images (  750 `real` /   750 `ai`)

Guarantees:
  1. Zero authentication required (`streaming=True` over public Arrow shards).
  2. Strict global MD5 deduplication across `train`, `val`, and `test` (prevents GenImage
     validation/test alias leakage).
  3. Stratified sampling across shuffled shards (`seed=42`) covering diverse ImageNet synsets.
  4. Lossless `.png` persistence (`compress_level=1`) preserving all high-frequency forensic cues.
"""

from __future__ import annotations

import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.utils import load_config, save_json, set_seed, setup_logger


def _decode_hf_image(raw_img: Any) -> Optional[Tuple[Image.Image, str]]:
    """Decode HF streaming image payload (bytes, dict{'bytes'}, or PIL.Image) and compute MD5."""
    try:
        if isinstance(raw_img, Image.Image):
            rgb = raw_img.convert("RGB")
            digest = hashlib.md5(rgb.tobytes()).hexdigest()
            return rgb, digest
        if isinstance(raw_img, dict) and raw_img.get("bytes") is not None:
            raw_bytes = raw_img["bytes"]
        elif isinstance(raw_img, (bytes, bytearray)):
            raw_bytes = bytes(raw_img)
        else:
            return None

        digest = hashlib.md5(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.load()
        return rgb, digest
    except Exception:
        return None


def _save_png_task(args: Tuple[Image.Image, Path]) -> None:
    img, dst_path = args
    img.save(dst_path, format="PNG", compress_level=1)


def stream_stratified_genimage(
    dataset_id: str,
    config_name: Optional[str],
    output_dir: Path,
    train_per_class: int = 4000,
    val_per_class: int = 750,
    test_per_class: int = 750,
    seed: int = 42,
    save_workers: int = 4,
) -> Dict[str, Dict[str, int]]:
    """
    Stream a stratified, balanced subset of GenImage (Stable Diffusion v1.4) directly to lossless PNGs.
    """
    from datasets import load_dataset

    logger = setup_logger("download")
    logger.info(
        f"Streaming dataset='{dataset_id}' (config='{config_name}') with seed={seed} -> {output_dir}"
    )
    logger.info(
        f"Target per class -> train={train_per_class}, val={val_per_class}, test={test_per_class} "
        f"(total={(train_per_class + val_per_class + test_per_class) * 2:,} lossless PNGs)"
    )

    ds_dict = load_dataset(dataset_id, config_name, streaming=True)
    available_splits = list(ds_dict.keys())
    logger.info(f"Available streaming splits: {available_splits}")

    seen_hashes: set[str] = set()
    summary_counts: Dict[str, Dict[str, int]] = {
        "train": {"real": 0, "ai": 0},
        "val": {"real": 0, "ai": 0},
        "test": {"real": 0, "ai": 0},
    }

    for split_name in ("train", "val", "test"):
        for cls_name in ("real", "ai"):
            target_dir = output_dir / split_name / cls_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for old_png in target_dir.glob("*.png"):
                old_png.unlink()

    def _parse_is_ai(row: Dict[str, Any], label_names: Optional[List[str]]) -> bool:
        raw_lbl = row.get("label")
        if label_names is not None and isinstance(raw_lbl, int) and 0 <= raw_lbl < len(label_names):
            name = str(label_names[raw_lbl]).lower()
            return any(k in name for k in ("fake", "ai", "synth", "gen", "artificial"))
        if isinstance(raw_lbl, str):
            return any(k in raw_lbl.lower() for k in ("fake", "ai", "synth", "gen", "artificial"))
        return int(raw_lbl) == 1

    with ThreadPoolExecutor(max_workers=save_workers) as pool:
        # 1. Stream TRAIN split (shuffled across all 189 shards + buffer for synset stratification)
        train_stream = ds_dict["train"].shuffle(seed=seed, buffer_size=2000)
        train_lbl_feat = ds_dict["train"].features.get("label")
        train_lbl_names = getattr(train_lbl_feat, "names", None)

        pending_futures = []
        pbar_train = tqdm(total=train_per_class * 2, desc="Streaming train (real + ai)")
        for row in train_stream:
            if (
                summary_counts["train"]["real"] >= train_per_class
                and summary_counts["train"]["ai"] >= train_per_class
            ):
                break

            is_ai = _parse_is_ai(row, train_lbl_names)
            cls_key = "ai" if is_ai else "real"
            if summary_counts["train"][cls_key] >= train_per_class:
                continue

            row_md5 = row.get("md5")
            if isinstance(row_md5, str) and row_md5 in seen_hashes:
                continue

            decoded = _decode_hf_image(row.get("image"))
            if decoded is None:
                continue
            rgb_img, calc_md5 = decoded
            final_hash = row_md5 if isinstance(row_md5, str) and len(row_md5) >= 12 else calc_md5
            if final_hash in seen_hashes:
                continue
            seen_hashes.add(final_hash)

            idx = summary_counts["train"][cls_key]
            dst_path = output_dir / "train" / cls_key / f"{cls_key}_{idx:05d}_{final_hash[:10]}.png"
            pending_futures.append(pool.submit(_save_png_task, (rgb_img, dst_path)))
            summary_counts["train"][cls_key] += 1
            pbar_train.update(1)

            if len(pending_futures) >= 128:
                for f in pending_futures:
                    f.result()
                pending_futures.clear()

        for f in pending_futures:
            f.result()
        pending_futures.clear()
        pbar_train.close()

        # 2. Stream held-out evaluation split (`test` or `validation`) and partition leak-free
        #    into disjoint `val` (750/class) and `test` (750/class) subsets!
        eval_source_key = "test" if "test" in ds_dict else ("validation" if "validation" in ds_dict else "train")
        eval_stream = ds_dict[eval_source_key].shuffle(seed=seed + 1, buffer_size=3000)
        eval_lbl_feat = ds_dict[eval_source_key].features.get("label")
        eval_lbl_names = getattr(eval_lbl_feat, "names", None)

        eval_needed = val_per_class + test_per_class
        eval_collected = {"real": 0, "ai": 0}
        # Deterministic interleaved assignment mask so val and test share identical synset distribution
        rng = np.random.default_rng(seed)
        assign_real = np.array(["val"] * val_per_class + ["test"] * test_per_class)
        assign_ai = np.array(["val"] * val_per_class + ["test"] * test_per_class)
        rng.shuffle(assign_real)
        rng.shuffle(assign_ai)
        assignments = {"real": assign_real, "ai": assign_ai}

        pbar_eval = tqdm(total=eval_needed * 2, desc="Streaming val+test (disjoint)")
        for row in eval_stream:
            if eval_collected["real"] >= eval_needed and eval_collected["ai"] >= eval_needed:
                break

            is_ai = _parse_is_ai(row, eval_lbl_names)
            cls_key = "ai" if is_ai else "real"
            if eval_collected[cls_key] >= eval_needed:
                continue

            row_md5 = row.get("md5")
            if isinstance(row_md5, str) and row_md5 in seen_hashes:
                continue

            decoded = _decode_hf_image(row.get("image"))
            if decoded is None:
                continue
            rgb_img, calc_md5 = decoded
            final_hash = row_md5 if isinstance(row_md5, str) and len(row_md5) >= 12 else calc_md5
            if final_hash in seen_hashes:
                continue
            seen_hashes.add(final_hash)

            pos = eval_collected[cls_key]
            target_split = str(assignments[cls_key][pos])
            split_idx = summary_counts[target_split][cls_key]
            dst_path = (
                output_dir / target_split / cls_key / f"{cls_key}_{split_idx:05d}_{final_hash[:10]}.png"
            )
            pending_futures.append(pool.submit(_save_png_task, (rgb_img, dst_path)))

            eval_collected[cls_key] += 1
            summary_counts[target_split][cls_key] += 1
            pbar_eval.update(1)

            if len(pending_futures) >= 128:
                for f in pending_futures:
                    f.result()
                pending_futures.clear()

        for f in pending_futures:
            f.result()
        pending_futures.clear()
        pbar_eval.close()

    manifest = {
        "dataset_id": dataset_id,
        "config_name": config_name,
        "seed": seed,
        "format": "PNG (lossless)",
        "unique_md5_verified": len(seen_hashes),
        "splits": summary_counts,
    }
    save_json(manifest, output_dir / "dataset_manifest.json")
    logger.info(f"Completed stratified streaming download! Summary: {summary_counts}")
    return summary_counts


def generate_synthetic_demo_dataset(
    output_dir: Path,
    num_per_class: int = 120,
    image_size: int = 256,
    seed: int = 42,
) -> None:
    """Procedural forensic synthetic demo dataset for offline unit testing."""
    logger = setup_logger("download")
    rng = np.random.default_rng(seed)

    splits = {"train": int(num_per_class * 0.7), "val": int(num_per_class * 0.15)}
    splits["test"] = num_per_class - splits["train"] - splits["val"]

    fy = np.fft.fftfreq(image_size)[:, None]
    fx = np.fft.fftfreq(image_size)[None, :]
    freq_radius = np.sqrt(fx**2 + fy**2) + 1e-4

    real_envelope = 1.0 / (freq_radius**1.15)
    fake_envelope = np.exp(-((freq_radius / 0.24) ** 2.4)) / (freq_radius**1.05)

    yy, xx = np.indices((image_size, image_size))
    checker = ((xx % 4 == 0).astype(np.float32) - 0.5) + ((yy % 4 == 0).astype(np.float32) - 0.5)

    for split_name, count in splits.items():
        for cls_name in ("real", "ai"):
            dst = output_dir / split_name / cls_name
            dst.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                channels = []
                for _ in range(3):
                    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(image_size, image_size)))
                    env = real_envelope if cls_name == "real" else fake_envelope
                    spatial = np.fft.ifft2(env * phase).real
                    spatial = (spatial - spatial.mean()) / (spatial.std() + 1e-6)
                    if cls_name == "real":
                        spatial = spatial + rng.normal(0.0, 0.18, size=spatial.shape)
                    else:
                        grid_amp = rng.uniform(0.08, 0.22)
                        spatial = spatial + grid_amp * checker + rng.normal(0.0, 0.04, size=spatial.shape)
                    spatial = np.clip((spatial * 45.0) + 127.5, 0, 255).astype(np.uint8)
                    channels.append(spatial)

                arr = np.stack(channels, axis=-1)
                Image.fromarray(arr, mode="RGB").save(dst / f"{cls_name}_{idx:04d}.png")

    logger.info(f"Synthetic demo dataset created at {output_dir.resolve()} ({num_per_class} images/class).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream & prepare stratified forensic dataset.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--source", type=str, choices=["huggingface", "synthetic_demo"], default="huggingface")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--hf-config", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--train-per-class", type=int, default=None)
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--test-per-class", type=int, default=None)
    parser.add_argument("--num-per-class", type=int, default=120)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    output_dir = Path(args.output_dir or cfg["data"]["data_dir"])
    if args.source == "huggingface":
        ds_id = args.dataset or cfg["data"]["hf_dataset_id"]
        hf_cfg = args.hf_config if args.hf_config is not None else cfg["data"].get("hf_config_name")
        counts_cfg = cfg["data"].get("split_counts_per_class", {"train": 4000, "val": 750, "test": 750})
        stream_stratified_genimage(
            dataset_id=ds_id,
            config_name=hf_cfg,
            output_dir=output_dir,
            train_per_class=int(args.train_per_class or counts_cfg["train"]),
            val_per_class=int(args.val_per_class or counts_cfg["val"]),
            test_per_class=int(args.test_per_class or counts_cfg["test"]),
            seed=seed,
        )
    else:
        generate_synthetic_demo_dataset(
            output_dir=output_dir,
            num_per_class=args.num_per_class,
            image_size=int(cfg["data"]["image_size"]),
            seed=seed,
        )


if __name__ == "__main__":
    main()
