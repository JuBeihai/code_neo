import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_image(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def load_mask(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = (arr > 0).astype(np.uint8) * 255
    return arr


def resize(arr: np.ndarray, resolution: int, interpolation: int) -> np.ndarray:
    return cv2.resize(arr, (resolution, resolution), interpolation=interpolation)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-root", required=True, help="Client folder containing data_npy and label_npy.")
    parser.add_argument("--output-dir", required=True, help="Diffusers train_data_dir to create.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args()

    client_root = Path(args.client_root)
    image_dir = client_root / "data_npy"
    label_dir = client_root / "label_npy"
    output_dir = Path(args.output_dir)
    out_images = output_dir / "images"
    out_conditions = output_dir / "conditioning_images"
    out_images.mkdir(parents=True, exist_ok=True)
    out_conditions.mkdir(parents=True, exist_ok=True)

    image_files = sorted(image_dir.glob("*.npy"))
    if not image_files:
        raise FileNotFoundError(f"No .npy images found in {image_dir}")

    metadata_path = output_dir / "metadata.jsonl"
    written = 0
    with metadata_path.open("w", encoding="utf-8") as f:
        for image_path in image_files:
            label_path = label_dir / image_path.name
            if not label_path.exists():
                continue

            image = resize(load_image(image_path), args.resolution, cv2.INTER_LINEAR)
            mask = resize(load_mask(label_path), args.resolution, cv2.INTER_NEAREST)
            condition = np.repeat(mask[..., None], 3, axis=-1)

            stem = image_path.stem
            image_rel = f"images/{stem}.png"
            condition_rel = f"conditioning_images/{stem}.png"
            Image.fromarray(image).save(output_dir / image_rel)
            Image.fromarray(condition).save(output_dir / condition_rel)
            f.write(json.dumps({
                "image": image_rel,
                "conditioning_image": condition_rel,
                "text": args.prompt,
                "source_file": os.fspath(image_path),
            }) + "\n")
            written += 1

    if written == 0:
        raise RuntimeError(f"No image/label pairs were written from {client_root}")
    print(f"Wrote {written} ControlNet training pairs to {output_dir}")


if __name__ == "__main__":
    main()
