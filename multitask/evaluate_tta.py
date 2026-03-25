"""Evaluate the multitask model at original image resolution with TTA.

TTA: original + horizontal flip, average seg probabilities before thresholding.
Multi-scale detection: 640 + 800, keep higher-confidence bbox.

Per-image inference: letterbox -> model -> upscale predictions -> compare with GT.
Reports: BBox IoU, Body IoU, Panel IoU, Mean IoU, Accuracy.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from skimage.transform import resize as sk_resize
from tqdm import tqdm
import torch

from model import YOLOv8DetSeg, NUM_CLASSES, SPACECRAFT_CLASSES

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "weights"

CLASS_TO_IDX = {name: idx for idx, name in enumerate(SPACECRAFT_CLASSES)}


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


def bbox_iou_xyxy(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def seg_iou(pred, target):
    pred, target = pred.astype(bool), target.astype(bool)
    inter = (pred & target).sum()
    union = (pred | target).sum()
    return 1.0 if union == 0 else float((inter + 1e-6) / (union + 1e-6))


def infer(model, image_bgr, device, input_size):
    """Run inference at a single scale. Returns det, seg_probs, r, pad."""
    img_lb, r, pad = letterbox(image_bgr, input_size)
    tensor = torch.from_numpy(
        np.ascontiguousarray(img_lb.transpose(2, 0, 1)[::-1])
    ).float().unsqueeze(0).to(device) / 255.0
    det, seg = model(tensor)
    seg_probs = torch.sigmoid(seg[0]).cpu().numpy()
    return det[0], seg_probs, r, pad


def unpad_seg(seg_probs, h, w, r, pad):
    """Remove letterbox padding and resize seg to original resolution."""
    new_w, new_h = int(round(w * r)), int(round(h * r))
    top = int(round(pad[1] - 0.1))
    left = int(round(pad[0] - 0.1))
    seg_crop = seg_probs[:, top:top+new_h, left:left+new_w]
    body = sk_resize(seg_crop[0], (h, w), order=1)
    panel = sk_resize(seg_crop[1], (h, w), order=1)
    return body, panel


def decode_det(det, r, pad, h, w):
    """Decode detection: best class, bbox in original coords, confidence."""
    cls_scores = det[4:]
    max_scores, max_cls = cls_scores.max(dim=0)
    best = max_scores.argmax()
    pred_cls = int(max_cls[best])
    confidence = max_scores[best].item()

    cx, cy, bw, bh = det[:4, best].cpu().numpy()
    pred_bbox = [
        (cx - bw / 2 - pad[0]) / r,
        (cy - bh / 2 - pad[1]) / r,
        (cx + bw / 2 - pad[0]) / r,
        (cy + bh / 2 - pad[1]) / r,
    ]
    return pred_cls, pred_bbox, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=str(WEIGHTS_DIR / 'best_multitask_s.pth'))
    parser.add_argument('--data_dir', default=str(DATA_DIR))
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--threshold', type=float, default=0.4)
    parser.add_argument('--no_tta', action='store_true', help='Disable TTA (flip)')
    parser.add_argument('--no_multiscale', action='store_true', help='Disable multi-scale detection')
    parser.add_argument('--scales', type=int, nargs='+', default=[640, 800],
                        help='Detection scales (default: 640 800)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get('config', {})
    model = YOLOv8DetSeg(
        version=cfg.get('version', 's'),
        num_classes=NUM_CLASSES,
        num_seg=2,
        fpn_channels=cfg.get('fpn_channels', 128),
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    use_tta = not args.no_tta
    use_multiscale = not args.no_multiscale
    scales = args.scales if use_multiscale else [640]

    print(f"Loaded {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")
    print(f"TTA: {'on' if use_tta else 'off'}, "
          f"Multi-scale: {'on' if use_multiscale else 'off'} {scales}, "
          f"Threshold: {args.threshold}")

    df = pd.read_csv(f'{args.data_dir}/{args.split}.csv')
    body_ious, panel_ious, bbox_ious = [], [], []
    correct = 0

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc='Evaluating'):
            cls_name = row['Class']
            image = cv2.imread(f'{args.data_dir}/images/{cls_name}/{args.split}/{row["Image name"]}')
            mask_rgb = cv2.imread(f'{args.data_dir}/masks/{cls_name}/{args.split}/{row["Mask name"]}')
            mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]

            # GT
            xmin, ymin, xmax, ymax = [int(x) for x in row['Bounding box'].strip('()').split(',')]
            gt_bbox = [xmin, ymin, xmax, ymax]
            gt_cls = CLASS_TO_IDX[cls_name]
            body_gt = (mask_rgb[:, :, 0] > 128) & (mask_rgb[:, :, 1] < 128) & (mask_rgb[:, :, 2] < 128)
            panel_gt = (mask_rgb[:, :, 2] > 128) & (mask_rgb[:, :, 0] < 128) & (mask_rgb[:, :, 1] < 128)

            # --- Multi-scale detection: keep best confidence ---
            best_cls, best_bbox, best_conf = None, None, -1
            for scale in scales:
                det, _, r, pad = infer(model, image, device, scale)
                pred_cls, pred_bbox, conf = decode_det(det, r, pad, h, w)
                if conf > best_conf:
                    best_cls, best_bbox, best_conf = pred_cls, pred_bbox, conf

            # --- Segmentation with TTA (always at 640) ---
            _, seg_probs_orig, r, pad = infer(model, image, device, 640)
            body_orig, panel_orig = unpad_seg(seg_probs_orig, h, w, r, pad)

            if use_tta:
                image_flip = cv2.flip(image, 1)
                _, seg_probs_flip, r_f, pad_f = infer(model, image_flip, device, 640)
                body_flip, panel_flip = unpad_seg(seg_probs_flip, h, w, r_f, pad_f)
                # Flip back
                body_flip = body_flip[:, ::-1]
                panel_flip = panel_flip[:, ::-1]
                # Average probabilities
                body_prob = (body_orig + body_flip) / 2.0
                panel_prob = (panel_orig + panel_flip) / 2.0
            else:
                body_prob = body_orig
                panel_prob = panel_orig

            pred_body = body_prob > args.threshold
            pred_panel = panel_prob > args.threshold

            body_ious.append(seg_iou(pred_body, body_gt))
            panel_ious.append(seg_iou(pred_panel, panel_gt))
            bbox_ious.append(bbox_iou_xyxy(best_bbox, gt_bbox))
            correct += int(best_cls == gt_cls)

    n = len(df)
    mean_body = np.mean(body_ious)
    mean_panel = np.mean(panel_ious)

    print(f"\nResults on {args.split} ({n} images):")
    print(f"  BBox IoU:   {np.mean(bbox_ious):.4f}")
    print(f"  Body IoU:   {mean_body:.4f}")
    print(f"  Panel IoU:  {mean_panel:.4f}")
    print(f"  Mean IoU:   {(mean_body + mean_panel) / 2:.4f}")
    print(f"  Accuracy:   {correct / n:.4f}")


if __name__ == '__main__':
    main()
