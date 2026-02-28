#!/usr/bin/env python3
"""
Predict on 4 random validation images and display a 2x2 grid
with class and bbox overlay.

Usage:
    python predict.py
    python predict.py --save output.png
    python predict.py --device cpu
"""

import os
import random
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
import torch.nn.functional as F

from model import YOLOv8, SPACECRAFT_CLASSES, NUM_CLASSES

CHECKPOINT = "/home/roman/SPARK_2026/weights/best_yolov8_n.pth"
VAL_IMAGES = "/home/roman/SPARK_2026/data/yolo/val/images"
INPUT_SIZE = 640


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = YOLOv8(
        version=cfg.get("version", "n"),
        num_classes=NUM_CLASSES,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


@torch.no_grad()
def predict(model, image_rgb, device):
    h, w = image_rgb.shape[:2]

    # Preprocess: resize, normalize to [0,1] (yolov8_det uses /255 not ImageNet norm)
    img = cv2.resize(image_rgb, (INPUT_SIZE, INPUT_SIZE))
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    # Forward: eval mode returns [B, 4+num_classes, 8400]
    output = model(tensor)  # [1, 14, 8400]

    pred = output[0]  # [14, 8400]
    box_coords = pred[:4, :]   # [4, 8400] cx, cy, w, h in pixels (at INPUT_SIZE)
    cls_scores = pred[4:, :]   # [10, 8400]

    # Find highest confidence anchor
    max_scores, max_cls = cls_scores.max(dim=0)  # [8400], [8400]
    best_idx = max_scores.argmax().item()

    pred_cls_idx = max_cls[best_idx].item()
    pred_class = SPACECRAFT_CLASSES[pred_cls_idx]
    confidence = max_scores[best_idx].item()

    # Get bbox in pixels at INPUT_SIZE, then scale to original image
    cx, cy, bw, bh = box_coords[:, best_idx].cpu().numpy()
    x1 = int((cx - bw / 2) / INPUT_SIZE * w)
    y1 = int((cy - bh / 2) / INPUT_SIZE * h)
    x2 = int((cx + bw / 2) / INPUT_SIZE * w)
    y2 = int((cy + bh / 2) / INPUT_SIZE * h)

    return pred_class, confidence, (x1, y1, x2, y2)


def visualize(image_rgb, pred_class, confidence, bbox, ax):
    """Draw image with bbox."""
    ax.imshow(image_rgb)

    # bbox
    x1, y1, x2, y2 = bbox
    rect = patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        linewidth=2, edgecolor="lime", facecolor="none",
    )
    ax.add_patch(rect)

    # label
    ax.text(
        x1, y1 - 6, f"{pred_class} {confidence:.0%}",
        fontsize=9, color="lime", fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.7, pad=2, edgecolor="none"),
    )
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--val_images", default=VAL_IMAGES)
    parser.add_argument("--save", default=None, help="Save figure to path")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    print(f"Device: {device}")

    exts = {".jpg", ".jpeg", ".png"}
    all_images = [
        os.path.join(args.val_images, f)
        for f in os.listdir(args.val_images)
        if os.path.splitext(f)[1].lower() in exts
    ]
    selected = random.sample(all_images, min(4, len(all_images)))
    print(f"Picked {len(selected)} / {len(all_images)} images")

    print("Loading model...")
    model = load_model(args.checkpoint, device)

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))

    for ax, img_path in zip(axes.flat, selected):
        image_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        pred_class, conf, bbox = predict(model, image_rgb, device)
        visualize(image_rgb, pred_class, conf, bbox, ax)
        print(f"  {os.path.basename(img_path)}: {pred_class} ({conf:.1%})")

    plt.suptitle("YOLOv8-det predictions: class + bbox (green)", fontsize=12)
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.save}")
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
