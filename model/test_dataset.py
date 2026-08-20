"""Quick sanity check for the dataset loader."""

import argparse

import matplotlib.pyplot as plt

from model.config import PNEUMOTHORAX
from model.dataset import SegmentationDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    dataset = SegmentationDataset(PNEUMOTHORAX, split=args.split)
    print(f"{args.split} samples: {len(dataset)}")
    print(f"positives: {sum(dataset.get_labels())}")

    image, mask = dataset[0]
    print(f"image shape: {tuple(image.shape)}")
    print(f"mask shape: {tuple(mask.shape)}")

    image_np = image.permute(1, 2, 0).numpy()
    mask_np = mask.squeeze(0).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image_np)
    axes[0].set_title("Image")
    axes[0].axis("off")
    axes[1].imshow(mask_np, cmap="gray")
    axes[1].set_title("Mask")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig("outputs/dataset_sample.png")
    print("Saved preview to outputs/dataset_sample.png")


if __name__ == "__main__":
    main()
