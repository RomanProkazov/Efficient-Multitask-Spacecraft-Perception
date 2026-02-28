#!/usr/bin/env python3
"""Dataset for YOLOv8DetSeg v4 — letterbox + /255 preprocessing.

Same as v2: mild augmentation only (HSV + horizontal flip).
No scale jitter, rotation, or noise (caused overfitting in v3).
"""
import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

SPACECRAFT_CLASSES = [
    'Cheops', 'LisaPathfinder', 'ObservationSat1', 'Proba2', 'Proba3',
    'Proba3ocs', 'Smart1', 'Soho', 'VenusExpress', 'XMM Newton'
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(SPACECRAFT_CLASSES)}
NUM_CLASSES = len(SPACECRAFT_CLASSES)


def parse_bbox(bbox_str):
    return [int(x.strip()) for x in bbox_str.strip('()').split(',')]


def xyxy_to_cxcywh(bbox, w, h):
    xmin, ymin, xmax, ymax = bbox
    return [(xmin+xmax)/2/w, (ymin+ymax)/2/h, (xmax-xmin)/w, (ymax-ymin)/h]


def letterbox(image, size, augment=True):
    """Resize + pad to square while preserving aspect ratio."""
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    if not augment:
        r = min(r, 1.0)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    pad_w = (size - new_w) / 2
    pad_h = (size - new_h) / 2

    if (w, h) != (new_w, new_h):
        interp = random.choice([cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_LINEAR,
                                cv2.INTER_NEAREST, cv2.INTER_LANCZOS4]) if augment else cv2.INTER_LINEAR
        image = cv2.resize(image, (new_w, new_h), interpolation=interp)

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT)
    return image, r, (pad_w, pad_h)


def letterbox_mask(mask, size, r, pad):
    """Apply same letterbox transform to a mask (H, W, C)."""
    h, w = mask.shape[:2]
    new_w, new_h = int(round(w * r)), int(round(h * r))
    if (w, h) != (new_w, new_h):
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    top = int(round(pad[1] - 0.1))
    bottom = int(round(pad[1] + 0.1))
    left = int(round(pad[0] - 0.1))
    right = int(round(pad[0] + 0.1))
    return cv2.copyMakeBorder(mask, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)


def decode_mask(mask_rgb, threshold=128):
    """RGB mask -> 2-channel binary: [body, panel]."""
    r, g, b = mask_rgb[:, :, 0], mask_rgb[:, :, 1], mask_rgb[:, :, 2]
    body  = ((r > threshold) & (g < threshold) & (b < threshold)).astype(np.float32)
    panel = ((b > threshold) & (r < threshold) & (g < threshold)).astype(np.float32)
    return np.stack([body, panel], axis=-1)


def augment_hsv(image, h=0.015, s=0.7, v=0.4):
    r = np.random.uniform(-1, 1, 3) * [h, s, v] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=r.dtype)
    lut_h = ((x * r[0]) % 180).astype('uint8')
    lut_s = np.clip(x * r[1], 0, 255).astype('uint8')
    lut_v = np.clip(x * r[2], 0, 255).astype('uint8')
    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=image)


class SPARKDetSegDataset(Dataset):
    def __init__(self, root_dir, split='train', input_size=640, augment=True):
        self.root_dir = root_dir
        self.split = split
        self.input_size = input_size
        self.augment = augment

        df = pd.read_csv(os.path.join(root_dir, f'{split}.csv'))
        self.samples = []
        for _, row in df.iterrows():
            cls_name = row['Class']
            self.samples.append({
                'img_path': f'{root_dir}/images/{cls_name}/{split}/{row["Image name"]}',
                'mask_path': f'{root_dir}/masks/{cls_name}/{split}/{row["Mask name"]}',
                'class_idx': CLASS_TO_IDX[cls_name],
                'bbox': parse_bbox(row['Bounding box']),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = cv2.imread(s['img_path'])
        mask_rgb = cv2.imread(s['mask_path'])
        h, w = image.shape[:2]

        # Decode mask to [body, panel]
        mask = decode_mask(cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB))

        # Bbox -> normalized cxcywh
        box = np.array([xyxy_to_cxcywh(s['bbox'], w, h)], dtype=np.float32)

        # Letterbox image and mask
        image, r, pad = letterbox(image, self.input_size, self.augment)
        mask = letterbox_mask(mask, self.input_size, r, pad)

        # Adjust bbox for letterbox
        box[:, 0] = (box[:, 0] * w * r + pad[0]) / self.input_size
        box[:, 1] = (box[:, 1] * h * r + pad[1]) / self.input_size
        box[:, 2] = box[:, 2] * w * r / self.input_size
        box[:, 3] = box[:, 3] * h * r / self.input_size
        box = np.clip(box, 0, 1)

        if self.augment:
            augment_hsv(image)
            if random.random() < 0.5:
                image = np.fliplr(image)
                mask = np.fliplr(mask)
                box[:, 0] = 1 - box[:, 0]

        # HWC BGR -> CHW RGB
        image = np.ascontiguousarray(image.transpose(2, 0, 1)[::-1])
        mask = np.ascontiguousarray(mask.transpose(2, 0, 1))  # [2, H, W]

        cls = np.array([[s['class_idx']]], dtype=np.float32)

        return (torch.from_numpy(image).float(),
                torch.from_numpy(mask).float(),
                torch.from_numpy(cls),
                torch.from_numpy(box),
                torch.zeros(1))  # idx placeholder

    @staticmethod
    def collate_fn(batch):
        imgs, masks, cls_list, box_list, idx_list = zip(*batch)
        cls = torch.cat(cls_list, 0)
        box = torch.cat(box_list, 0)
        new_idx = []
        for i, idx in enumerate(idx_list):
            new_idx.append(idx + i)
        idx = torch.cat(new_idx, 0)

        targets = {'cls': cls, 'box': box, 'idx': idx}
        return torch.stack(imgs, 0), torch.stack(masks, 0), targets


def create_dataloaders(data_dir, input_size=640, batch_size=16, num_workers=4):
    train_ds = SPARKDetSegDataset(data_dir, 'train', input_size, augment=True)
    val_ds = SPARKDetSegDataset(data_dir, 'val', input_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              collate_fn=SPARKDetSegDataset.collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            collate_fn=SPARKDetSegDataset.collate_fn)
    return train_loader, val_loader
