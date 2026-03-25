import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
import torch

from model import YOLOv8, NUM_CLASSES, SPACECRAFT_CLASSES

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR    = ROOT / "data"
WEIGHTS_DIR = ROOT / "weights"
INPUT_SIZE  = 640

CLASS_TO_IDX = {name: idx for idx, name in enumerate(SPACECRAFT_CLASSES)}


def bbox_iou(b1, b2):
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=str(WEIGHTS_DIR / 'best_detector_s.pth'))
    parser.add_argument('--data_dir',   default=str(DATA_DIR))
    parser.add_argument('--split',      default='val', choices=['train', 'val'])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg  = ckpt.get('config', {})
    model = YOLOv8(version=cfg.get('version', 'n'), num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    df = pd.read_csv(f'{args.data_dir}/{args.split}.csv')

    bbox_ious = []
    correct = 0

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc='Evaluating'):
            cls_name  = row['Class']
            img_name  = row['Image name']
            image     = cv2.imread(f'{args.data_dir}/images/{cls_name}/{args.split}/{img_name}')
            image     = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w      = image.shape[:2]

            xmin, ymin, xmax, ymax = [int(x) for x in row['Bounding box'].strip('()').split(',')]
            gt_bbox = [xmin, ymin, xmax, ymax]
            gt_cls  = CLASS_TO_IDX[cls_name]

            img = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
            tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

            # output: [1, 4+num_classes, num_anchors]
            out = model(tensor)[0]  # [4+num_classes, num_anchors]
            boxes = out[:4]         # cx, cy, w, h in 640-pixel coords
            scores = out[4:]        # class scores (sigmoid)

            # best detection: highest class score across all anchors
            max_scores, max_cls = scores.max(dim=0)  # per anchor
            best_anchor = max_scores.argmax()
            pred_cls = int(max_cls[best_anchor])

            # scale bbox back to original resolution
            cx, cy, bw, bh = boxes[:, best_anchor].cpu().numpy()
            sx, sy = w / INPUT_SIZE, h / INPUT_SIZE
            pred_bbox = [
                (cx - bw / 2) * sx,
                (cy - bh / 2) * sy,
                (cx + bw / 2) * sx,
                (cy + bh / 2) * sy,
            ]

            bbox_ious.append(bbox_iou(pred_bbox, gt_bbox))
            correct += int(pred_cls == gt_cls)

    n = len(df)
    print(f"\nResults on {args.split} ({n} images):")
    print(f"  BBox IoU:  {np.mean(bbox_ious):.4f}")
    print(f"  Accuracy:  {correct / n:.4f}")


if __name__ == '__main__':
    main()
