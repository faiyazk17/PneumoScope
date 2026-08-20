"""Load a trained checkpoint for interactive use."""

import argparse

import torch

from model.checkpoints import load_model_weights
from model.config import PNEUMOTHORAX
from model.unet_model import UNet


def load_model(checkpoint_path: str, device: str = "cuda") -> UNet:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = UNet(n_channels=3, n_classes=1).to(dev)
    load_model_weights(model, checkpoint_path, dev)
    model.eval()
    print(f"Model loaded from {checkpoint_path} on {dev}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/pneumothorax/best_model.pth",
    )
    args = parser.parse_args()
    load_model(args.checkpoint)


if __name__ == "__main__":
    main()
