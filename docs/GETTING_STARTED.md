# Getting Started — PneumoScope Task 1 (Pneumothorax)

This is **task #1** in a multi-organ segmentation platform. The pipeline is reusable; future tasks swap config + data.

## Hardware (your RTX 3050 is fine)

- Default batch size: **8** (fits 4GB VRAM)
- Training at 256×256 on ~10k images: expect **a few hours**, not days
- Use the toy dataset first to verify everything works

## Option A — Smoke test (no download, ~2 min)

```bash
pip install -r requirements-core.txt

python scripts/create_toy_dataset.py --count 60
python -m model.prepare_dataset
python -m model.create_splits
python -m model.train --epochs 3 --batch-size 4
python -m model.evaluate --split test
python -m model.inference data/images/toy_0001.png --output outputs/demo.png
```

## Option B — Real Kaggle dataset

1. Download [SIIM-ACR Pneumothorax](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation/data) (requires Kaggle account).

2. You need paired PNG/JPG files:
   - `data/images/` — chest X-rays
   - `data/masks/` — binary masks (same filenames)

   If you only have RLE masks in CSV, decode them first (many Kaggle notebooks do this). Your earlier workflow already assumed decoded PNG masks.

3. Run the pipeline:

```bash
pip install -r requirements-core.txt

python -m model.prepare_dataset
python -m model.create_splits
python -m model.train
python -m model.evaluate --split test --sweep-thresholds
tensorboard --logdir runs/pneumothorax
```

## Pipeline order

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `prepare_dataset` | Raw PNG → `.pt` tensors (256×256) |
| 2 | `create_splits` | Stratified 70/15/15 train/val/test |
| 3 | `train` | Train U-Net, save `best_model.pth` |
| 4 | `evaluate` | Report Dice + IoU on held-out test set |
| 5 | `inference` | Overlay prediction on a new X-ray |

## Outputs

- Checkpoints: `checkpoints/pneumothorax/best_model.pth`
- Splits: `data/splits/pneumothorax.json`
- TensorBoard: `runs/pneumothorax/`

## Troubleshooting

- **CUDA OOM**: `--batch-size 4` or `--batch-size 2`
- **Slow on CPU**: use toy dataset or `--epochs 5` for debugging
- **No GPU detected**: install CUDA-enabled PyTorch from [pytorch.org](https://pytorch.org)
