## PneumoScope — Pneumothorax Segmentation (Task #1)

AI segmentation of **pneumothorax** regions in chest X-rays using U-Net (PyTorch).

This is the first task in a broader vision: multi-organ, multi-disease segmentation across scan types. The pipeline is built to be reusable — future tasks swap config + dataset, not the whole codebase.

---

## Quick start

**Full walkthrough:** [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)

```bash
pip install -r requirements-core.txt

# Smoke test (no Kaggle download)
python scripts/create_toy_dataset.py --count 60
python -m model.prepare_dataset
python -m model.create_splits
python -m model.train --epochs 3
python -m model.evaluate --split test
```

---

## Pipeline

| Step | Command |
|------|---------|
| Preprocess | `python -m model.prepare_dataset` |
| Split data | `python -m model.create_splits` |
| Train | `python -m model.train` |
| Evaluate | `python -m model.evaluate --split test` |
| Inference | `python -m model.inference path/to/xray.png` |
| Monitor | `tensorboard --logdir runs/pneumothorax` |

Default batch size is **8** (safe for RTX 3050 4GB). Use `--batch-size 4` if you hit OOM.

---

## Project structure

```
PneumoScope/
├── model/
│   ├── config.py          # Task + train settings (swap for new tasks)
│   ├── dataset.py         # Reusable segmentation dataset
│   ├── create_splits.py   # Stratified train/val/test
│   ├── prepare_dataset.py # Raw images → .pt tensors
│   ├── train.py
│   ├── evaluate.py        # Dice + IoU on held-out split
│   ├── inference.py       # Single-image prediction + overlay
│   └── unet_model.py
├── scripts/
│   ├── preprocess.py
│   └── create_toy_dataset.py
├── docs/GETTING_STARTED.md
└── data/                  # gitignored — images, masks, splits
```

---

## Metrics

- **Dice** and **IoU** on a held-out **test** split (not used during training)
- Training minimizes **BCE + Dice loss**; early stopping tracks **validation Dice**

---

## Dataset

Kaggle [SIIM-ACR Pneumothorax](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation/data) — PNG/JPG images with binary masks, resized to 256×256.

---

## Tech stack

Python · PyTorch · OpenCV · TensorBoard · scikit-learn
