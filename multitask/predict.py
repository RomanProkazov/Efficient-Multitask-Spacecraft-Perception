"""Predict on random images with bbox, class, and segmentation overlay.

Usage:
    python predict.py
    python predict.py --save output.png
"""
import os
import random
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from model import YOLOv8DetSeg, NUM_CLASSES, SPACECRAFT_CLASSES

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights" / "best_multitask_s.pth"
VAL_IMAGES = ROOT / "data" / "images" / "test"
INPUT_SIZE = 640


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
def predict(model, image_rgb, device):
    h, w = image_rgb.shape[:2]
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    img_lb, r, pad = letterbox(image_bgr, INPUT_SIZE)

    tensor = torch.from_numpy(
        np.ascontiguousarray(img_lb.transpose(2, 0, 1)[::-1])
    ).float().unsqueeze(0).to(device) / 255.0

    det, seg = model(tensor)

    # Best detection
    pred = det[0]  # [14, 8400]
    cls_scores = pred[4:]
    max_scores, max_cls = cls_scores.max(dim=0)
    best = max_scores.argmax()
    pred_cls = int(max_cls[best])
    confidence = max_scores[best].item()

    # Bbox -> original coords
    cx, cy, bw, bh = pred[:4, best].cpu().numpy()
    x1 = int((cx - bw / 2 - pad[0]) / r)
    y1 = int((cy - bh / 2 - pad[1]) / r)
    x2 = int((cx + bw / 2 - pad[0]) / r)
    y2 = int((cy + bh / 2 - pad[1]) / r)

    # Seg -> crop letterbox, resize to original
    seg_probs = torch.sigmoid(seg[0]).cpu().numpy()  # [2, 640, 640]
    new_w, new_h = int(round(w * r)), int(round(h * r))
    top = int(round(pad[1] - 0.1))
    left = int(round(pad[0] - 0.1))
    seg_crop = seg_probs[:, top:top+new_h, left:left+new_w]

    from skimage.transform import resize as sk_resize
    body_mask = sk_resize(seg_crop[0], (h, w), order=1) > 0.4
    panel_mask = sk_resize(seg_crop[1], (h, w), order=1) > 0.4

    return SPACECRAFT_CLASSES[pred_cls], confidence, (x1, y1, x2, y2), body_mask, panel_mask


def visualize(image_rgb, pred_class, confidence, bbox, body_mask, panel_mask, ax):
    overlay = image_rgb.copy().astype(np.float32)
    alpha = 0.4
    overlay[body_mask] = overlay[body_mask] * (1 - alpha) + np.array([255, 50, 50], dtype=np.float32) * alpha
    overlay[panel_mask] = overlay[panel_mask] * (1 - alpha) + np.array([50, 50, 255], dtype=np.float32) * alpha
    ax.imshow(overlay.astype(np.uint8))

    x1, y1, x2, y2 = bbox
    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                              linewidth=2, edgecolor='lime', facecolor='none')
    ax.add_patch(rect)

    ax.text(x1, y1 - 6, f'{pred_class} {confidence:.0%}',
            fontsize=9, color='lime', fontweight='bold',
            bbox=dict(facecolor='black', alpha=0.7, pad=2, edgecolor='none'))
    ax.axis('off')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=str(CHECKPOINT))
    parser.add_argument('--image_dir', default=str(VAL_IMAGES))
    parser.add_argument('--save', default=None)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else args.device if args.device != 'auto' else 'cpu'
    )

    exts = {'.jpg', '.jpeg', '.png'}
    all_images = [os.path.join(args.image_dir, f)
                  for f in os.listdir(args.image_dir)
                  if os.path.splitext(f)[1].lower() in exts]
    selected = random.sample(all_images, min(4, len(all_images)))

    model = load_model(args.checkpoint, device)

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for ax, img_path in zip(axes.flat, selected):
        image_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        pred_class, conf, bbox, body, panel = predict(model, image_rgb, device)
        visualize(image_rgb, pred_class, conf, bbox, body, panel, ax)
        print(f"  {os.path.basename(img_path)}: {pred_class} ({conf:.1%})")

    plt.suptitle('Multitask model: bbox (green) + body (red) + panel (blue)', fontsize=12)
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches='tight')
        print(f'Saved to {args.save}')
    else:
        plt.show()
    plt.close()


if __name__ == '__main__':
    main()
