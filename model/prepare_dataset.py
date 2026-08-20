"""Convert raw PNG/JPG images and masks to preprocessed .pt tensors."""

import argparse
import os
from pathlib import Path

import cv2
import torch

from model.config import PNEUMOTHORAX, TaskConfig, ensure_dirs
from scripts.preprocess import preprocess_image_and_mask


def prepare_dataset(task: TaskConfig) -> int:
    ensure_dirs(task)

    image_dir = Path(task.raw_images_dir)
    mask_dir = Path(task.raw_masks_dir)
    processed_img_dir = Path(task.processed_images_dir)
    processed_mask_dir = Path(task.processed_masks_dir)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Raw images not found at {image_dir}. "
            "See docs/GETTING_STARTED.md for dataset setup."
        )

    image_files = sorted(os.listdir(image_dir))
    saved = 0

    for fname in image_files:
        image_path = image_dir / fname
        mask_path = mask_dir / fname
        if not mask_path.is_file():
            print(f"Skipping {fname}: no matching mask")
            continue

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            print(f"Skipping {fname}: failed to read image or mask")
            continue

        image, mask = preprocess_image_and_mask(image, mask, task.image_size)

        image_tensor = torch.tensor(image.transpose(2, 0, 1), dtype=torch.float32)
        mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        out_name = Path(fname).with_suffix(".pt").name
        torch.save(image_tensor, processed_img_dir / out_name)
        torch.save(mask_tensor, processed_mask_dir / out_name)
        saved += 1

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw images/masks to .pt")
    parser.add_argument("--task", default="pneumothorax", choices=["pneumothorax"])
    args = parser.parse_args()

    task = PNEUMOTHORAX if args.task == "pneumothorax" else TaskConfig(name=args.task)
    count = prepare_dataset(task)
    print(f"Preprocessed {count} samples into {task.processed_images_dir}")


if __name__ == "__main__":
    main()
