#!/usr/bin/env python3
"""Generate submission zip for SPARK 2026 evaluation — v4 (no TTA).

Single-scale inference at 640, no augmentation.

Outputs submission.zip containing:
  - detection.csv: filename, class, bbox (x_min, y_min, x_max, y_max)
  - test_XXXXX_layer.npz: boolean (H, W, 3) — channel 0 = body, channel 2 = panel
All files at zip root (no subfolders).
"""
import os
import argparse
import zipfile

import cv2
import numpy as np
from tqdm import tqdm
import torch
from skimage.transform import resize as sk_resize

from model import YOLOv8DetSeg, NUM_CLASSES, SPACECRAFT_CLASSES

CHECKPOINT = "/home/roman/SPARK_2026/weights/best_detseg_v4_s.pth"
TEST_DIR = "/home/roman/SPARK_2026/data/images/test"
OUTPUT_DIR = "/home/roman/SPARK_2026/submission"


def letterbox(image, size):
    h, w = image.shape[:2]
    r = min(size / h, size / w, 1.0)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    pad_w, pad_h = (size - new_w) / 2, (size - new_h) / 2
    if (w, h) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT)
    return image, r, (pad_w, pad_h)


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get('config', {})
    model = YOLOv8DetSeg(
        version=cfg.get('version', 's'),
        num_classes=NUM_CLASSES,
        num_seg=2,
        fpn_channels=cfg.get('fpn_channels', 128),
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model


@torch.no_grad()
def predict(model, image_bgr, device, threshold=0.4):
    """Single-scale prediction without TTA."""
    h, w = image_bgr.shape[:2]
    img_lb, r, pad = letterbox(image_bgr, 640)

    tensor = torch.from_numpy(
        np.ascontiguousarray(img_lb.transpose(2, 0, 1)[::-1])
    ).float().unsqueeze(0).to(device) / 255.0

    det, seg = model(tensor)

    # Detection
    pred = det[0]
    cls_scores = pred[4:]
    max_scores, max_cls = cls_scores.max(dim=0)
    best = max_scores.argmax()
    pred_cls = int(max_cls[best])

    cx, cy, bw, bh = pred[:4, best].cpu().numpy()
    x1 = int(round((cx - bw / 2 - pad[0]) / r))
    y1 = int(round((cy - bh / 2 - pad[1]) / r))
    x2 = int(round((cx + bw / 2 - pad[0]) / r))
    y2 = int(round((cy + bh / 2 - pad[1]) / r))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    # Segmentation
    seg_probs = torch.sigmoid(seg[0]).cpu().numpy()
    new_w, new_h = int(round(w * r)), int(round(h * r))
    top = int(round(pad[1] - 0.1))
    left = int(round(pad[0] - 0.1))
    seg_crop = seg_probs[:, top:top+new_h, left:left+new_w]
    body_mask = sk_resize(seg_crop[0], (h, w), order=1) > threshold
    panel_mask = sk_resize(seg_crop[1], (h, w), order=1) > threshold

    return SPACECRAFT_CLASSES[pred_cls], (x1, y1, x2, y2), body_mask, panel_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=CHECKPOINT)
    parser.add_argument('--test_dir', default=TEST_DIR)
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threshold', type=float, default=0.4)
    args = parser.parse_args()

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else args.device if args.device != 'auto' else 'cpu'
    )

    model = load_model(args.checkpoint, device)
    os.makedirs(args.output_dir, exist_ok=True)

    exts = {'.jpg', '.jpeg', '.png'}
    images = sorted([f for f in os.listdir(args.test_dir) if os.path.splitext(f)[1].lower() in exts])
    print(f"Processing {len(images)} test images (threshold={args.threshold}, no TTA)...")

    det_rows = []
    npz_files = []

    for fname in tqdm(images, desc='Inference'):
        image_bgr = cv2.imread(os.path.join(args.test_dir, fname))
        h, w = image_bgr.shape[:2]
        cls_name, bbox, body, panel = predict(model, image_bgr, device, threshold=args.threshold)

        x1, y1, x2, y2 = bbox
        det_rows.append(f"{fname},{cls_name},\"({x1}, {y1}, {x2}, {y2})\"")

        mask = np.zeros((h, w, 3), dtype=bool)
        mask[:, :, 0] = body
        mask[:, :, 2] = panel

        npz_name = fname.replace('_img.jpg', '_layer').replace('_img.jpeg', '_layer').replace('_img.png', '_layer')
        npz_name = npz_name if npz_name.endswith('.npz') else npz_name + '.npz'
        npz_path = os.path.join(args.output_dir, npz_name)
        np.savez_compressed(npz_path, data=mask)
        npz_files.append((npz_name, npz_path))

    csv_path = os.path.join(args.output_dir, 'detection.csv')
    with open(csv_path, 'w') as f:
        f.write("filename,class,bbox\n")
        f.write("\n".join(det_rows) + "\n")

    zip_path = os.path.join(args.output_dir, 'submission.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, 'detection.csv')
        for npz_name, npz_path in npz_files:
            zf.write(npz_path, npz_name)

    print(f"\nSaved {csv_path} ({len(det_rows)} rows)")
    print(f"Saved {len(npz_files)} mask files")
    print(f"Created {zip_path}")


if __name__ == '__main__':
    main()
