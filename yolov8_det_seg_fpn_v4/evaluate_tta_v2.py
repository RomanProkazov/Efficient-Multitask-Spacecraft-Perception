#!/usr/bin/env python3
"""Evaluate YOLOv8DetSeg v4 with full TTA for both detection and segmentation.

Detection TTA: multi-scale + horizontal flip.
  --bbox_avg: average bboxes across all views (weighted by confidence)
  default: keep highest-confidence bbox

Segmentation TTA: flip + optional multi-scale seg averaging.

Reports: BBox IoU, Body IoU, Panel IoU, Mean IoU, Accuracy.
"""
import argparse
import numpy as np
import pandas as pd
import cv2
from skimage.transform import resize as sk_resize
from tqdm import tqdm
import torch

from model import YOLOv8DetSeg, NUM_CLASSES, SPACECRAFT_CLASSES

DATA_DIR = "/home/roman/SPARK_2026/data"
WEIGHTS_DIR = "/home/roman/SPARK_2026/weights"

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
    img_lb, r, pad = letterbox(image_bgr, input_size)
    tensor = torch.from_numpy(
        np.ascontiguousarray(img_lb.transpose(2, 0, 1)[::-1])
    ).float().unsqueeze(0).to(device) / 255.0
    det, seg = model(tensor)
    seg_probs = torch.sigmoid(seg[0]).cpu().numpy()
    return det[0], seg_probs, r, pad


def unpad_seg(seg_probs, h, w, r, pad):
    new_w, new_h = int(round(w * r)), int(round(h * r))
    top = int(round(pad[1] - 0.1))
    left = int(round(pad[0] - 0.1))
    seg_crop = seg_probs[:, top:top+new_h, left:left+new_w]
    body = sk_resize(seg_crop[0], (h, w), order=1)
    panel = sk_resize(seg_crop[1], (h, w), order=1)
    return body, panel


def decode_det(det, r, pad, h, w):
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


def flip_bbox_horizontal(bbox, w):
    """Flip bbox horizontally: [x1,y1,x2,y2] -> [w-x2, y1, w-x1, y2]."""
    return [w - bbox[2], bbox[1], w - bbox[0], bbox[3]]


def weighted_avg_bboxes(bboxes, confs):
    """Average bboxes weighted by confidence scores."""
    confs = np.array(confs)
    weights = confs / confs.sum()
    bboxes = np.array(bboxes)
    return (bboxes * weights[:, None]).sum(axis=0).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=f'{WEIGHTS_DIR}/best_detseg_v4_s.pth')
    parser.add_argument('--data_dir', default=DATA_DIR)
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--scales', type=int, nargs='+', default=[640, 800],
                        help='Scales for detection and seg (default: 640 800)')
    parser.add_argument('--seg_scales', type=int, nargs='+', default=None,
                        help='Scales for seg TTA (default: same as --scales)')
    parser.add_argument('--no_tta', action='store_true', help='Disable all TTA')
    parser.add_argument('--no_det_flip', action='store_true',
                        help='Disable flip TTA for detection')
    parser.add_argument('--bbox_avg', action='store_true',
                        help='Average bboxes (weighted by conf) instead of best-conf')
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
    det_flip = use_tta and not args.no_det_flip
    det_scales = args.scales
    seg_scales = args.seg_scales if args.seg_scales else args.scales

    print(f"Loaded {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")
    print(f"TTA: {'on' if use_tta else 'off'}, "
          f"Det scales: {det_scales}, Seg scales: {seg_scales}, "
          f"Det flip: {'on' if det_flip else 'off'}, "
          f"BBox avg: {'on' if args.bbox_avg else 'off (best-conf)'}, "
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

            xmin, ymin, xmax, ymax = [int(x) for x in row['Bounding box'].strip('()').split(',')]
            gt_bbox = [xmin, ymin, xmax, ymax]
            gt_cls = CLASS_TO_IDX[cls_name]
            body_gt = (mask_rgb[:, :, 0] > 128) & (mask_rgb[:, :, 1] < 128) & (mask_rgb[:, :, 2] < 128)
            panel_gt = (mask_rgb[:, :, 2] > 128) & (mask_rgb[:, :, 0] < 128) & (mask_rgb[:, :, 1] < 128)

            image_flip = cv2.flip(image, 1) if use_tta else None

            # === Detection: collect bboxes from all views ===
            all_cls, all_bboxes, all_confs = [], [], []

            for scale in det_scales:
                det, _, r, pad = infer(model, image, device, scale)
                pred_cls, pred_bbox, conf = decode_det(det, r, pad, h, w)
                all_cls.append(pred_cls)
                all_bboxes.append(pred_bbox)
                all_confs.append(conf)

                if det_flip:
                    det_f, _, r_f, pad_f = infer(model, image_flip, device, scale)
                    pred_cls_f, pred_bbox_f, conf_f = decode_det(det_f, r_f, pad_f, h, w)
                    # Flip bbox back to original coords
                    pred_bbox_f = flip_bbox_horizontal(pred_bbox_f, w)
                    all_cls.append(pred_cls_f)
                    all_bboxes.append(pred_bbox_f)
                    all_confs.append(conf_f)

            # Pick class from best confidence
            best_idx = int(np.argmax(all_confs))
            best_cls = all_cls[best_idx]

            if args.bbox_avg:
                best_bbox = weighted_avg_bboxes(all_bboxes, all_confs)
            else:
                best_bbox = all_bboxes[best_idx]

            # === Segmentation: multi-scale + flip TTA ===
            seg_views = []
            for scale in seg_scales:
                _, seg_probs, r, pad = infer(model, image, device, scale)
                body, panel = unpad_seg(seg_probs, h, w, r, pad)
                seg_views.append((body, panel))

                if use_tta:
                    _, seg_probs_f, r_f, pad_f = infer(model, image_flip, device, scale)
                    body_f, panel_f = unpad_seg(seg_probs_f, h, w, r_f, pad_f)
                    seg_views.append((body_f[:, ::-1], panel_f[:, ::-1]))

            body_prob = np.mean([v[0] for v in seg_views], axis=0)
            panel_prob = np.mean([v[1] for v in seg_views], axis=0)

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
