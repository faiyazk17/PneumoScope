"""Train U-Net for pneumothorax segmentation."""

import argparse
import os
import time
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.checkpoints import best_model_path, load_checkpoint, save_checkpoint
from model.config import DEFAULT_TRAIN, PNEUMOTHORAX, TaskConfig, TrainConfig, ensure_dirs
from model.create_splits import create_splits, save_splits
from model.dataset import SegmentationDataset
from model.losses import DiceBCELoss
from model.metrics import dice_coeff
from model.positive_sampler import PositiveOversampleSampler
from model.unet_model import UNet

torch.backends.cudnn.benchmark = True


def _ensure_splits(task: TaskConfig, train_cfg: TrainConfig) -> None:
    if not Path(task.splits_path).exists():
        print(f"No splits file at {task.splits_path}; creating splits...")
        splits = create_splits(task, train_cfg)
        save_splits(splits, task.splits_path)


def train(
    task: TaskConfig,
    train_cfg: TrainConfig,
    resume_checkpoint: str | None = None,
) -> None:
    ensure_dirs(task)
    _ensure_splits(task, train_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dataset = SegmentationDataset(task, split="train")
    val_dataset = SegmentationDataset(task, split="val")

    labels = train_dataset.get_labels()
    sampler = PositiveOversampleSampler(
        labels, num_samples=len(train_dataset), positive_ratio=train_cfg.positive_sample_ratio
    )

    loader_kwargs = {"pin_memory": device.type == "cuda"}
    if train_cfg.num_workers > 0:
        loader_kwargs["num_workers"] = train_cfg.num_workers
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        sampler=sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    empty_masks = sum(1 for label in labels if label == 0)
    print(f"Train samples: {len(train_dataset)} ({empty_masks} without pneumothorax)")
    print(f"Val samples: {len(val_dataset)}")

    model = UNet(n_channels=task.n_channels, n_classes=task.n_classes).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    scaler = GradScaler(device.type, enabled=device.type == "cuda")

    start_epoch = 1
    best_val_dice = 0.0
    epochs_without_improvement = 0

    if resume_checkpoint == "best":
        best_path = best_model_path(task.checkpoint_dir)
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
            print(f"Loaded best model from {best_path}")
    elif resume_checkpoint:
        start_epoch = load_checkpoint(model, optimizer, resume_checkpoint, device) + 1

    writer = SummaryWriter(log_dir=task.log_dir)

    for epoch in range(start_epoch, train_cfg.epochs + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        running_dice = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg.epochs}")
        for batch_idx, (images, masks) in enumerate(loop):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device.type, enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            batch_dice = dice_coeff(outputs, masks).item()
            running_loss += loss.detach().item()
            running_dice += batch_dice
            loop.set_postfix(loss=float(loss), dice=batch_dice)

            if batch_idx % 10 == 0:
                global_step = (epoch - 1) * len(train_loader) + batch_idx
                writer.add_scalar("Loss/train_batch", float(loss), global_step)
                writer.add_scalar("Dice/train_batch", batch_dice, global_step)

        avg_loss = running_loss / len(train_loader)
        avg_dice = running_dice / len(train_loader)
        print(f"Epoch {epoch} — train loss: {avg_loss:.4f}, dice: {avg_dice:.4f}")
        writer.add_scalar("Loss/train_epoch", avg_loss, epoch)
        writer.add_scalar("Dice/train_epoch", avg_dice, epoch)

        save_checkpoint(model, optimizer, epoch, task.checkpoint_dir)
        print(f"Epoch {epoch} duration: {(time.time() - start_time) / 60:.2f} min")

        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                outputs = model(images)
                val_loss += float(criterion(outputs, masks))
                val_dice += dice_coeff(outputs, masks).item()

        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
        print(f"Epoch {epoch} — val loss: {avg_val_loss:.4f}, dice: {avg_val_dice:.4f}")
        writer.add_scalar("Loss/val_epoch", avg_val_loss, epoch)
        writer.add_scalar("Dice/val_epoch", avg_val_dice, epoch)

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_model_path(task.checkpoint_dir))
            print(f"New best model saved (val Dice: {best_val_dice:.4f})")
        else:
            epochs_without_improvement += 1
            print(f"No val Dice improvement for {epochs_without_improvement} epoch(s)")

        if epochs_without_improvement >= train_cfg.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    writer.close()
    print(f"Training complete. Best val Dice: {best_val_dice:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train segmentation model")
    parser.add_argument("--task", default="pneumothorax", choices=["pneumothorax"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN.epochs)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN.batch_size)
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN.learning_rate)
    parser.add_argument("--resume", default=None, help="Checkpoint path or 'best'")
    args = parser.parse_args()

    task = PNEUMOTHORAX
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    train(task, train_cfg, resume_checkpoint=args.resume)


if __name__ == "__main__":
    main()
