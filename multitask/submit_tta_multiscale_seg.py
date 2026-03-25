"""Generate packaged predictions with TTA and multi-scale segmentation averaging.

TTA: horizontal flip averaging for segmentation.
Multi-scale: average seg probabilities at 640 + 800 (not just detection).
Multi-scale detection: 640 + 800.
"""
import os
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
import torch
from skimage.transform import resize as sk_resize

from model import YOLOv8DetSeg, NUM_CLASSES, SPACECRAFT_CLASSES

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights" / "best_multitask_s.pth"
TEST_DIR = ROOT / "data" / "images" / "test"
OUTPUT_DIR = ROOT / "submissions" / "main_run"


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


def infer_single(model, image_bgr, device, input_size):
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
    x1 = int(round((cx - bw / 2 - pad[0]) / r))
    y1 = int(round((cy - bh / 2 - pad[1]) / r))
    x2 = int(round((cx + bw / 2 - pad[0]) / r))
    y2 = int(round((cy + bh / 2 - pad[1]) / r))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return pred_cls, (x1, y1, x2, y2), confidence


@torch.no_grad()
def predict(model, image_bgr, device, threshold=0.4, seg_scales=(640, 800), det_scales=(640, 800)):
    """TTA + multi-scale seg averaging."""
    h, w = image_bgr.shape[:2]

    # Multi-scale detection
    best_cls, best_bbox, best_conf = None, None, -1
    for scale in det_scales:
        det, _, r, pad = infer_single(model, image_bgr, device, scale)
        pred_cls, bbox, conf = decode_det(det, r, pad, h, w)
        if conf > best_conf:
            best_cls, best_bbox, best_conf = pred_cls, bbox, conf

    # Multi-scale seg + flip TTA
    # For each scale: original + flipped, then average all
    body_accum = np.zeros((h, w), dtype=np.float64)
    panel_accum = np.zeros((h, w), dtype=np.float64)
    n_views = 0

    for scale in seg_scales:
        # Original
        _, seg_probs, r, pad = infer_single(model, image_bgr, device, scale)
        body, panel = unpad_seg(seg_probs, h, w, r, pad)
        body_accum += body
        panel_accum += panel
        n_views += 1

        # Flipped
        image_flip = cv2.flip(image_bgr, 1)
        _, seg_flip, r_f, pad_f = infer_single(model, image_flip, device, scale)
        body_f, panel_f = unpad_seg(seg_flip, h, w, r_f, pad_f)
        body_accum += body_f[:, ::-1]
        panel_accum += panel_f[:, ::-1]
        n_views += 1

    body_prob = body_accum / n_views
    panel_prob = panel_accum / n_views

    body_mask = body_prob > threshold
    panel_mask = panel_prob > threshold

    return SPACECRAFT_CLASSES[best_cls], best_bbox, body_mask, panel_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=str(CHECKPOINT))
    parser.add_argument('--test_dir', default=str(TEST_DIR))
    parser.add_argument('--output_dir', default=str(OUTPUT_DIR))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threshold', type=float, default=0.4)
    parser.add_argument('--seg_scales', type=int, nargs='+', default=[640, 800],
                        help='Seg scales to average (default: 640 800)')
    parser.add_argument('--det_scales', type=int, nargs='+', default=[640, 800],
                        help='Detection scales (default: 640 800)')
    args = parser.parse_args()

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else args.device if args.device != 'auto' else 'cpu'
    )

    model = load_model(args.checkpoint, device)
    os.makedirs(args.output_dir, exist_ok=True)

    exts = {'.jpg', '.jpeg', '.png'}
    images = sorted([f for f in os.listdir(args.test_dir) if os.path.splitext(f)[1].lower() in exts])
    print(f"Processing {len(images)} test images (threshold={args.threshold}, "
          f"TTA=on, seg_scales={args.seg_scales}, det_scales={args.det_scales})...")

    det_rows = []
    npz_files = []

    for fname in tqdm(images, desc='Inference'):
        image_bgr = cv2.imread(os.path.join(args.test_dir, fname))
        h, w = image_bgr.shape[:2]
        cls_name, bbox, body, panel = predict(
            model, image_bgr, device,
            threshold=args.threshold,
            seg_scales=args.seg_scales,
            det_scales=args.det_scales,
        )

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
