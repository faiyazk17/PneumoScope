"""Evaluate a trained model on val or test split (Dice + IoU)."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.checkpoints import best_model_path, load_model_weights
from model.config import DEFAULT_TRAIN, PNEUMOTHORAX, TaskConfig
from model.dataset import SegmentationDataset
from model.metrics import dice_coeff, iou_coeff
from model.unet_model import UNet


def evaluate_split(
    task: TaskConfig,
    split: str,
    checkpoint_path: str | None = None,
    threshold: float = 0.5,
    batch_size: int = DEFAULT_TRAIN.batch_size,
    sweep_thresholds: bool = False,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or str(best_model_path(task.checkpoint_dir))

    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}. Train first: python -m model.train"
        )

    dataset = SegmentationDataset(task, split=split)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=DEFAULT_TRAIN.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet(n_channels=task.n_channels, n_classes=task.n_classes).to(device)
    load_model_weights(model, checkpoint_path, device)
    model.eval()

    def run_at_threshold(thresh: float) -> dict[str, float]:
        dices, ious = [], []
        with torch.no_grad():
            for images, masks in loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                outputs = model(images)
                dices.append(dice_coeff(outputs, masks, threshold=thresh).item())
                ious.append(iou_coeff(outputs, masks, threshold=thresh).item())
        return {
            "dice": sum(dices) / len(dices),
            "iou": sum(ious) / len(ious),
            "threshold": thresh,
            "samples": len(dataset),
        }

    if not sweep_thresholds:
        return run_at_threshold(threshold)

    best = {"dice": 0.0, "iou": 0.0, "threshold": threshold}
    results = []
    for thresh in [i / 10 for i in range(1, 10)]:
        metrics = run_at_threshold(thresh)
        results.append(metrics)
        if metrics["dice"] > best["dice"]:
            best = metrics

    best["all_thresholds"] = results
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sweep-thresholds", action="store_true")
    parser.add_argument("--save", default=None, help="Write metrics JSON to this path")
    args = parser.parse_args()

    task = PNEUMOTHORAX
    metrics = evaluate_split(
        task,
        split=args.split,
        checkpoint_path=args.checkpoint,
        threshold=args.threshold,
        sweep_thresholds=args.sweep_thresholds,
    )

    print(f"\n=== {args.split} set ({metrics['samples']} samples) ===")
    print(f"Dice: {metrics['dice']:.4f}")
    print(f"IoU:  {metrics['iou']:.4f}")
    print(f"Threshold: {metrics['threshold']:.1f}")

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {args.save}")


if __name__ == "__main__":
    main()
