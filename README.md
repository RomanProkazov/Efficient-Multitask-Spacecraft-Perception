# SPARK 2026 — Spacecraft Detection & Segmentation

YOLOv8-based detection and segmentation for the SPARK 2026 competition.

## Architecture

Two-stage training pipeline:

1. **`yolov8_det/`** — Detection-only YOLOv8-s training
2. **`yolov8_det_seg_fpn_v4/`** — Joint detection + segmentation with FPN seg head

The detection model is trained first, then its backbone/neck/det-head weights are loaded as initialization for the joint det+seg model.

## Model: YOLOv8DetSeg-s (v4)

- **Backbone:** YOLOv8-s (depth=1/3, width=1/2)
- **Detection:** 3-scale FPN+PAN neck, DFL-based box regression, 10 spacecraft classes
- **Segmentation:** FPN seg head with stride-4 skip connection, 2 channels (body + solar panel)
- **Parameters:** ~10.86M

## Training

### Step 1: Train detection model
```bash
cd yolov8_det
python train.py --version s --epochs 300 --batch_size 16
```
Produces `weights/best_yolov8_s.pth`.

### Step 2: Train joint det+seg model
```bash
cd yolov8_det_seg_fpn_v4
python train.py --version s --epochs 150 --batch_size 16 --fpn_channels 128
```
Loads det weights automatically. Produces `weights/best_detseg_v4_s.pth`.

## Inference & Evaluation

```bash
cd yolov8_det_seg_fpn_v4

# Evaluate on val set (with TTA)
python evaluate_tta.py --threshold 0.5

# Generate submission (with TTA + multi-scale detection)
python submit_tta.py --threshold 0.5

# Multi-scale seg TTA submission
python submit_tta_multiscale_seg.py --threshold 0.5
```

## Data

Expected directory structure (not included in repo — transfer via SSD):
```
data/
  train.csv
  val.csv
  images/{class_name}/{train,val}/*.jpg
  masks/{class_name}/{train,val}/*.png
weights/
  best_yolov8_s.pth          # detection pretrained
  best_detseg_v4_s.pth       # final model
```

## Dependencies

- PyTorch >= 2.0
- OpenCV (cv2)
- scikit-image
- pandas
- tqdm
- numpy
