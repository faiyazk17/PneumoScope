"""Generate a tiny synthetic dataset to smoke-test the full pipeline without Kaggle data."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def create_toy_sample(index: int, size=(256, 256)) -> tuple[np.ndarray, np.ndarray]:
    h, w = size
    image = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (w - 30, h - 30), (180, 180, 180), 2)

    mask = np.zeros((h, w), dtype=np.uint8)
    if index % 3 != 0:
        cx = 80 + (index * 17) % (w - 160)
        cy = 80 + (index * 23) % (h - 160)
        cv2.ellipse(mask, (cx, cy), (35, 25), 0, 0, 360, 255, -1)

    noise = np.random.randint(0, 15, (h, w, 3), dtype=np.uint8)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image, mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Create toy dataset for pipeline testing")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--output-images", default="data/images")
    parser.add_argument("--output-masks", default="data/masks")
    args = parser.parse_args()

    img_dir = Path(args.output_images)
    mask_dir = Path(args.output_masks)
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        image, mask = create_toy_sample(i)
        name = f"toy_{i:04d}.png"
        cv2.imwrite(str(img_dir / name), image)
        cv2.imwrite(str(mask_dir / name), mask)

    positives = sum(1 for i in range(args.count) if i % 3 != 0)
    print(f"Created {args.count} toy samples in {img_dir}")
    print(f"  positives={positives}, negatives={args.count - positives}")


if __name__ == "__main__":
    main()
