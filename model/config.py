from dataclasses import dataclass
from pathlib import Path


@dataclass
class TaskConfig:
    """Task-specific settings. Copy and edit for future organs/diseases."""

    name: str = "pneumothorax"
    raw_images_dir: str = "data/images"
    raw_masks_dir: str = "data/masks"
    processed_images_dir: str = "data/processed/images"
    processed_masks_dir: str = "data/processed/masks"
    splits_path: str = "data/splits/pneumothorax.json"
    checkpoint_dir: str = "checkpoints/pneumothorax"
    log_dir: str = "runs/pneumothorax"
    image_size: tuple[int, int] = (256, 256)
    n_channels: int = 3
    n_classes: int = 1
    # Set e.g. "train" for Kaggle SIIM filenames; None loads all paired samples.
    filename_filter: str | None = None


@dataclass
class TrainConfig:
    """Training hyperparameters tuned for laptop GPUs (e.g. RTX 3050 4GB)."""

    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 1e-4
    patience: int = 5
    num_workers: int = 4
    positive_sample_ratio: float = 0.5
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_seed: int = 42


PNEUMOTHORAX = TaskConfig()
DEFAULT_TRAIN = TrainConfig()


def ensure_dirs(task: TaskConfig) -> None:
    for path in (
        task.processed_images_dir,
        task.processed_masks_dir,
        Path(task.splits_path).parent,
        task.checkpoint_dir,
        task.log_dir,
    ):
        Path(path).mkdir(parents=True, exist_ok=True)
