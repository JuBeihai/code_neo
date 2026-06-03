import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return (arr > 0).astype(np.uint8)
    arr = np.array(Image.open(path).convert("L"))
    return (arr > 127).astype(np.uint8)


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        return arr[..., :3].astype(np.uint8)
    return np.array(Image.open(path).convert("RGB"))


def segment_generated_image(image_rgb: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    l_channel = lab[..., 0]
    saturation = hsv[..., 1]

    dark_threshold = np.percentile(l_channel, 45)
    sat_threshold = max(25, np.percentile(saturation, 50))
    raw = ((l_channel < dark_threshold) & (saturation > sat_threshold)).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel, iterations=1)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Keep an Otsu fallback for low-saturation generated samples.
    if raw.sum() < 0.002 * raw.size:
        _, otsu = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        raw = cv2.morphologyEx(otsu.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)

    stats_count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    cleaned = np.zeros_like(raw)
    for label_id in range(1, stats_count):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            cleaned[labels == label_id] = 1
    return cleaned.astype(np.uint8)


def count_instances(mask: np.ndarray, min_area: int) -> int:
    stats_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    count = 0
    for label_id in range(1, stats_count):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            count += 1
    return count


def metrics(pred: np.ndarray, target: np.ndarray, min_area: int) -> dict[str, float]:
    if pred.shape != target.shape:
        pred = cv2.resize(pred, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_NEAREST)
    pred = (pred > 0).astype(np.uint8)
    target = (target > 0).astype(np.uint8)

    intersection = int((pred & target).sum())
    pred_sum = int(pred.sum())
    target_sum = int(target.sum())
    union = int((pred | target).sum())
    dice = (2 * intersection) / (pred_sum + target_sum) if pred_sum + target_sum else 1.0
    iou = intersection / union if union else 1.0

    pred_count = count_instances(pred, min_area)
    target_count = count_instances(target, min_area)
    count_error = abs(pred_count - target_count)
    count_relative_error = count_error / max(target_count, 1)

    return {
        "dice": dice,
        "iou": iou,
        "pred_count": float(pred_count),
        "target_count": float(target_count),
        "count_error": float(count_error),
        "count_relative_error": count_relative_error,
        "pred_area": float(pred_sum),
        "target_area": float(target_sum),
    }


def find_pairs(client_dir: Path) -> list[tuple[Path, Path]]:
    image_dir = client_dir / "data_png"
    mask_dir = client_dir / "label_png"
    image_suffix = ".png"
    if not image_dir.exists() or not mask_dir.exists():
        image_dir = client_dir / "data_npy"
        mask_dir = client_dir / "label_npy"
        image_suffix = ".npy"

    pairs = []
    for image_path in sorted(image_dir.glob(f"*{image_suffix}")):
        mask_path = mask_dir / image_path.name
        if not mask_path.exists() and image_suffix == ".png":
            mask_path = mask_dir / image_path.name.replace(".png", ".npy")
        if mask_path.exists():
            pairs.append((image_path, mask_path))
    return pairs


def summarize(rows: list[dict[str, str | float]]) -> dict[str, dict[str, float]]:
    fields = ["dice", "iou", "count_error", "count_relative_error", "pred_count", "target_count", "pred_area", "target_area"]
    summary: dict[str, dict[str, float]] = {}
    clients = sorted({str(row["client"]) for row in rows})
    for client in ["ALL", *clients]:
        selected = rows if client == "ALL" else [row for row in rows if row["client"] == client]
        client_summary = {"samples": float(len(selected))}
        for field in fields:
            values = np.array([float(row[field]) for row in selected], dtype=np.float64)
            client_summary[f"{field}_mean"] = float(values.mean()) if len(values) else 0.0
            client_summary[f"{field}_std"] = float(values.std(ddof=0)) if len(values) else 0.0
        summary[client] = client_summary
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--clients", nargs="+", required=True)
    parser.add_argument("--min-area", type=int, default=12)
    parser.add_argument("--max-area", type=int, default=20000)
    parser.add_argument("--preview-count", type=int, default=6)
    args = parser.parse_args()

    generated_root = Path(args.generated_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float]] = []
    previews_dir = output_dir / "segmentation_previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    for client in args.clients:
        pairs = find_pairs(generated_root / client)
        if not pairs:
            raise FileNotFoundError(f"No generated image/mask pairs found for {client}")
        for index, (image_path, mask_path) in enumerate(pairs):
            image = load_image(image_path)
            target = load_mask(mask_path)
            pred = segment_generated_image(image, args.min_area, args.max_area)
            item = metrics(pred, target, args.min_area)
            rows.append({"client": client, "image": str(image_path), "mask": str(mask_path), **item})

            if index < args.preview_count:
                if pred.shape != target.shape:
                    pred_show = cv2.resize(pred, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_NEAREST)
                    image_show = cv2.resize(image, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_LINEAR)
                else:
                    pred_show = pred
                    image_show = image
                target_rgb = np.repeat((target * 255)[..., None], 3, axis=-1)
                pred_rgb = np.zeros_like(target_rgb)
                pred_rgb[..., 0] = pred_show * 255
                image_show = image_show.astype(np.uint8)
                canvas = np.concatenate([target_rgb, image_show, pred_rgb], axis=1)
                Image.fromarray(canvas).save(previews_dir / f"{client}_{index:04d}_target_image_pred.png")

    csv_path = output_dir / "control_consistency_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary_path = output_dir / "control_consistency_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
