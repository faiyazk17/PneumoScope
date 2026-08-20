"""Create stratified train/val/test splits and save to JSON."""

import argparse
import json
import os
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split

from model.config import DEFAULT_TRAIN, PNEUMOTHORAX, TaskConfig, TrainConfig, ensure_dirs


def _collect_files(task: TaskConfig) -> tuple[list[str], list[int]]:
    image_dir = Path(task.processed_images_dir)
    mask_dir = Path(task.processed_masks_dir)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"No processed images at {image_dir}. "
            "Run: python -m model.prepare_dataset"
        )

    files = sorted(os.listdir(image_dir))
    if task.filename_filter:
        files = [f for f in files if task.filename_filter in f]

    labels = []
    paired_files = []
    for fname in files:
        mask_path = mask_dir / fname
        if not mask_path.is_file():
            continue
        mask = torch.load(mask_path, weights_only=True)
        paired_files.append(fname)
        labels.append(int(mask.sum() > 0))

    return paired_files, labels


def create_splits(task: TaskConfig, train_cfg: TrainConfig) -> dict[str, list[str]]:
    files, labels = _collect_files(task)
    if len(files) < 3:
        raise ValueError(
            f"Need at least 3 samples to split; found {len(files)} in "
            f"{task.processed_images_dir}"
        )

    val_test_ratio = train_cfg.val_ratio + train_cfg.test_ratio
    train_files, val_test_files, train_labels, val_test_labels = train_test_split(
        files,
        labels,
        test_size=val_test_ratio,
        random_state=train_cfg.split_seed,
        stratify=labels,
    )

    relative_test_ratio = train_cfg.test_ratio / val_test_ratio
    val_files, test_files = train_test_split(
        val_test_files,
        test_size=relative_test_ratio,
        random_state=train_cfg.split_seed,
        stratify=val_test_labels,
    )

    splits = {
        "train": sorted(train_files),
        "val": sorted(val_files),
        "test": sorted(test_files),
        "meta": {
            "task": task.name,
            "total": len(files),
            "positives": sum(labels),
            "negatives": len(labels) - sum(labels),
            "seed": train_cfg.split_seed,
            "ratios": {
                "train": train_cfg.train_ratio,
                "val": train_cfg.val_ratio,
                "test": train_cfg.test_ratio,
            },
        },
    }
    return splits


def save_splits(splits: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/val/test splits")
    parser.add_argument("--task", default="pneumothorax", choices=["pneumothorax"])
    args = parser.parse_args()

    task = PNEUMOTHORAX if args.task == "pneumothorax" else TaskConfig(name=args.task)
    ensure_dirs(task)

    splits = create_splits(task, DEFAULT_TRAIN)
    save_splits(splits, task.splits_path)

    meta = splits["meta"]
    print(f"Saved splits to {task.splits_path}")
    print(
        f"  train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}"
    )
    print(
        f"  positives={meta['positives']}, negatives={meta['negatives']} (all splits)"
    )


if __name__ == "__main__":
    main()
