import json
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

from model.config import TaskConfig


class SegmentationDataset(Dataset):
    """Loads preprocessed image/mask tensor pairs for any segmentation task."""

    def __init__(
        self,
        task: TaskConfig,
        split: str | None = None,
        file_names: list[str] | None = None,
    ):
        self.image_dir = task.processed_images_dir
        self.mask_dir = task.processed_masks_dir

        if file_names is not None:
            self.files = file_names
        else:
            self.files = self._discover_files(task, split)

        self.labels = []
        for fname in self.files:
            mask = torch.load(os.path.join(self.mask_dir, fname), weights_only=True)
            self.labels.append(int(mask.sum() > 0))

    def _discover_files(self, task: TaskConfig, split: str | None) -> list[str]:
        splits_path = Path(task.splits_path)
        if split and splits_path.exists():
            with open(splits_path, encoding="utf-8") as f:
                splits = json.load(f)
            if split not in splits:
                raise ValueError(
                    f"Split '{split}' not in {splits_path}. "
                    f"Available: {list(splits.keys())}"
                )
            return sorted(splits[split])

        all_files = sorted(os.listdir(self.image_dir))
        if task.filename_filter:
            all_files = [f for f in all_files if task.filename_filter in f]

        paired = []
        for fname in all_files:
            mask_path = os.path.join(self.mask_dir, fname)
            if os.path.isfile(mask_path):
                paired.append(fname)
        return paired

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        fname = self.files[idx]
        image = torch.load(
            os.path.join(self.image_dir, fname), weights_only=True
        )
        mask = torch.load(os.path.join(self.mask_dir, fname), weights_only=True)
        return image, mask

    def get_labels(self) -> list[int]:
        return self.labels


# Backward-compatible alias
PneumoDataset = SegmentationDataset
