"""Backward-compatible wrapper. Prefer: python -m model.evaluate --sweep-thresholds"""

from model.evaluate import evaluate_split
from model.config import PNEUMOTHORAX

if __name__ == "__main__":
    metrics = evaluate_split(PNEUMOTHORAX, split="val", sweep_thresholds=True)
    print(f"\nBest threshold: {metrics['threshold']:.1f}")
    print(f"Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}")
