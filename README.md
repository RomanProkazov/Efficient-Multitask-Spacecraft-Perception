# SPARK 2026 Spacecraft Perception

General project repository for the SPARK 2026 spacecraft detection and segmentation pipeline.

This repo contains the final training and inference code for the models used in the project, without bundled checkpoints or competition submission artifacts. The main pipeline is:

1. `detector/` for single-object spacecraft detection and classification
2. `multitask/` for joint detection + segmentation

## Model summary

The final joint model predicts:

- spacecraft class
- one bounding box
- two segmentation channels: spacecraft body and solar panel

## Repository layout

- `detector/`: detector model, dataset, training, evaluation, and prediction utilities
- `multitask/`: main multitask model, training loop, evaluation, prediction, and exportable packaged inference
- `requirements.txt`: Python dependencies for the code in this repository

## Setup

Install PyTorch for your CUDA version first, then install the remaining dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12 and recent CUDA-enabled PyTorch builds.

## Dataset structure

Expected directory layout:

```text
data/
  train.csv
  val.csv
  images/<Class>/<train|val>/*.jpg
  masks/<Class>/<train|val>/*.png
```

CSV columns:

- `Image name`
- `Mask name`
- `Class`
- `Bounding box` formatted as `(x1, y1, x2, y2)`

Test images can be placed separately, for example in `data/images/test/`.

## Training

### 1. Train the detector

```bash
python3 detector/train.py --version s --epochs 300 --batch_size 16
```

This writes checkpoints to `weights/`.

### 2. Train the multitask model

```bash
python3 multitask/train.py \
  --version s \
  --epochs 150 \
  --batch_size 16 \
  --fpn_channels 128
```

By default, the script initializes the multitask backbone from the detector checkpoint in `weights/best_detector_s.pth`.

## Evaluation and inference

Detector:

```bash
python3 detector/evaluate.py --checkpoint weights/best_detector_s.pth
```

Main multitask model:

```bash
python3 multitask/evaluate_tta.py \
  --checkpoint weights/best_multitask_s.pth \
  --threshold 0.4
```

Visualization:

```bash
python3 multitask/predict.py \
  --checkpoint weights/best_multitask_s.pth \
  --image_dir data/images/test
```

Submission-style packaged inference:

```bash
python3 multitask/submit_tta_multiscale_seg.py \
  --checkpoint weights/best_multitask_s.pth \
  --test_dir data/images/test \
  --output_dir submissions/main_run
```

## Notes

- Model weights are intentionally not included in the repository.
- The repo keeps the training code and the final working inference paths, not every experiment variant from the original workspace.
- Generated checkpoints, logs, and packaged outputs are ignored by git.
