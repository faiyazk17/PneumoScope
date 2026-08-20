"""Run inference on a single chest X-ray image."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from model.checkpoints import best_model_path, load_model_weights
from model.config import PNEUMOTHORAX
from model.unet_model import UNet
from scripts.preprocess import preprocess_image_and_mask


def predict_mask(
    image_path: str,
    checkpoint_path: str | None = None,
    threshold: float = 0.5,
    image_size=(256, 256),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or str(best_model_path(PNEUMOTHORAX.checkpoint_dir))

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    processed, _ = preprocess_image_and_mask(
        image_bgr,
        np.zeros(image_bgr.shape[:2], dtype=np.uint8),
        size=image_size,
    )
    tensor = torch.tensor(processed.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    model = UNet(n_channels=3, n_classes=1).to(device)
    load_model_weights(model, checkpoint_path, device)
    model.eval()

    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.sigmoid(logits).cpu().numpy()[0, 0]

    mask = (probs > threshold).astype(np.uint8)
    display_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    display_image = cv2.resize(display_image, image_size)
    return display_image, mask, probs


def save_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    output_path: str,
    alpha: float = 0.4,
) -> None:
    overlay = image_rgb.copy()
    red = np.zeros_like(image_rgb)
    red[:, :, 0] = 255
    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (
        (1 - alpha) * overlay[mask_bool] + alpha * red[mask_bool]
    ).astype(np.uint8)
    cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment pneumothorax in a chest X-ray")
    parser.add_argument("image", help="Path to input X-ray (PNG/JPG)")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default="outputs/prediction_overlay.png")
    args = parser.parse_args()

    image_rgb, mask, _ = predict_mask(
        args.image,
        checkpoint_path=args.checkpoint,
        threshold=args.threshold,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_overlay(image_rgb, mask, str(out_path))
    print(f"Saved overlay to {out_path}")


if __name__ == "__main__":
    main()
