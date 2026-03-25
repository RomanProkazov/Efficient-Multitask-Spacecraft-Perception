"""
SPARK 2026 Dataset for YOLOv8 Detection

Loads spacecraft images with bounding boxes for object detection.
Format compatible with YOLOv8 training pipeline.

BBox format: normalized [cx, cy, w, h] in range [0, 1]
"""
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# Spacecraft classes - defined directly, no yaml needed
SPACECRAFT_CLASSES = [
    'Cheops', 'LisaPathfinder', 'ObservationSat1', 'Proba2', 'Proba3',
    'Proba3ocs', 'Smart1', 'Soho', 'VenusExpress', 'XMM Newton'
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(SPACECRAFT_CLASSES)}
NUM_CLASSES = len(SPACECRAFT_CLASSES)


def parse_bbox_string(bbox_str):
    """Parse bounding box string from CSV: "(xmin, ymin, xmax, ymax)" """
    bbox_str = bbox_str.strip("()")
    coords = [int(x.strip()) for x in bbox_str.split(",")]
    return coords  # [xmin, ymin, xmax, ymax]


def xyxy_to_cxcywh(bbox, img_w, img_h):
    """Convert [xmin, ymin, xmax, ymax] to normalized [cx, cy, w, h]."""
    xmin, ymin, xmax, ymax = bbox
    cx = (xmin + xmax) / 2 / img_w
    cy = (ymin + ymax) / 2 / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    return [cx, cy, w, h]


def resample():
    """Random interpolation method."""
    choices = (cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_LINEAR,
               cv2.INTER_NEAREST, cv2.INTER_LANCZOS4)
    return random.choice(choices)


def resize(image, input_size, augment=True):
    """Resize and pad image while maintaining aspect ratio."""
    shape = image.shape[:2]  # [height, width]
    r = min(input_size / shape[0], input_size / shape[1])
    if not augment:
        r = min(r, 1.0)

    pad = int(round(shape[1] * r)), int(round(shape[0] * r))
    w = (input_size - pad[0]) / 2
    h = (input_size - pad[1]) / 2

    if shape[::-1] != pad:
        image = cv2.resize(image, dsize=pad,
                          interpolation=resample() if augment else cv2.INTER_LINEAR)

    top, bottom = int(round(h - 0.1)), int(round(h + 0.1))
    left, right = int(round(w - 0.1)), int(round(w + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT)

    return image, (r, r), (w, h)


def augment_hsv(image, h=0.015, s=0.7, v=0.4):
    """HSV color-space augmentation."""
    r = np.random.uniform(-1, 1, 3) * [h, s, v] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))

    x = np.arange(0, 256, dtype=r.dtype)
    lut_h = ((x * r[0]) % 180).astype('uint8')
    lut_s = np.clip(x * r[1], 0, 255).astype('uint8')
    lut_v = np.clip(x * r[2], 0, 255).astype('uint8')

    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=image)


class SPARKDetectionDataset(Dataset):
    """
    SPARK Dataset for YOLOv8 detection training.

    Returns:
        image: (3, H, W) tensor
        cls: (N, 1) class indices
        box: (N, 4) normalized boxes [cx, cy, w, h] in [0, 1]
        idx: (N,) sample indices for batching
    """

    def __init__(self, root_dir, split='train', input_size=640, augment=True):
        self.root_dir = root_dir
        self.split = split
        self.input_size = input_size
        self.augment = augment

        # Load labels from CSV
        csv_path = os.path.join(root_dir, f"{split}.csv")
        self.labels_df = pd.read_csv(csv_path)

        # Build list of samples
        self.samples = []
        for _, row in self.labels_df.iterrows():
            sat_name = row['Class']
            img_name = row['Image name']
            bbox_str = row['Bounding box']

            img_path = f'{root_dir}/images/{sat_name}/{split}/{img_name}'
            class_idx = CLASS_TO_IDX[sat_name]
            bbox_corners = parse_bbox_string(bbox_str)

            self.samples.append({
                'img_path': img_path,
                'class_idx': class_idx,
                'bbox_corners': bbox_corners,
            })

        self.n = len(self.samples)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        sample = self.samples[index]

        # Load image
        image = cv2.imread(sample['img_path'])
        if image is None:
            raise FileNotFoundError(f"Could not load {sample['img_path']}")

        h, w = image.shape[:2]

        # Convert bbox to normalized cxcywh format
        bbox_xyxy = sample['bbox_corners']
        bbox_cxcywh = xyxy_to_cxcywh(bbox_xyxy, w, h)

        # Label: [class_idx, cx, cy, w, h]
        label = np.array([[sample['class_idx'], *bbox_cxcywh]], dtype=np.float32)

        # Resize image
        image, ratio, pad = resize(image, self.input_size, self.augment)

        # Adjust bbox for resize/pad
        if label.size:
            # Adjust normalized coords for new image size
            label[:, 1] = (label[:, 1] * w * ratio[0] + pad[0]) / self.input_size
            label[:, 2] = (label[:, 2] * h * ratio[1] + pad[1]) / self.input_size
            label[:, 3] = label[:, 3] * w * ratio[0] / self.input_size
            label[:, 4] = label[:, 4] * h * ratio[1] / self.input_size

        cls = label[:, 0:1]
        box = label[:, 1:5]

        # Clip to [0, 1]
        box = np.clip(box, 0, 1)

        if self.augment:
            # HSV augmentation
            augment_hsv(image)

            # Flip left-right (50% chance)
            if random.random() < 0.5:
                image = np.fliplr(image)
                if len(box):
                    box[:, 0] = 1 - box[:, 0]

        nl = len(box)
        target_cls = torch.zeros((nl, 1))
        target_box = torch.zeros((nl, 4))
        if nl:
            target_cls = torch.from_numpy(cls).float()
            target_box = torch.from_numpy(box).float()

        # Convert HWC to CHW, BGR to RGB
        image = image.transpose((2, 0, 1))[::-1]
        image = np.ascontiguousarray(image)

        return torch.from_numpy(image).float(), target_cls, target_box, torch.zeros(nl)

    @staticmethod
    def collate_fn(batch):
        """Collate function for DataLoader."""
        samples, cls, box, indices = zip(*batch)

        cls = torch.cat(cls, dim=0)
        box = torch.cat(box, dim=0)

        new_indices = list(indices)
        for i in range(len(indices)):
            new_indices[i] = new_indices[i] + i
        indices = torch.cat(new_indices, dim=0)

        targets = {
            'cls': cls,
            'box': box,
            'idx': indices
        }
        return torch.stack(samples, dim=0), targets


def create_dataloaders(data_dir, input_size=640, batch_size=16, num_workers=4):
    """Create train and validation dataloaders."""
    train_dataset = SPARKDetectionDataset(
        root_dir=data_dir,
        split='train',
        input_size=input_size,
        augment=True
    )

    val_dataset = SPARKDetectionDataset(
        root_dir=data_dir,
        split='val',
        input_size=input_size,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=SPARKDetectionDataset.collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=SPARKDetectionDataset.collate_fn
    )

    return train_loader, val_loader


if __name__ == "__main__":
    DATA_DIR = DEFAULT_DATA_DIR

    print(f"Classes: {SPACECRAFT_CLASSES}")
    print(f"Number of classes: {NUM_CLASSES}")

    # Test dataset
    dataset = SPARKDetectionDataset(
        root_dir=DATA_DIR,
        split='train',
        input_size=640,
        augment=False  # no augment for testing
    )

    print(f"\nDataset size: {len(dataset)}")

    # Get a sample
    img, cls, box, idx = dataset[0]
    print(f"\nSample:")
    print(f"  Image shape: {img.shape}")
    print(f"  Class: {cls}")
    print(f"  Box (cx, cy, w, h) normalized: {box}")

    # Test DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True,
                       num_workers=0, collate_fn=SPARKDetectionDataset.collate_fn)
    batch = next(iter(loader))
    print(f"\nBatch:")
    print(f"  Images shape: {batch[0].shape}")
    print(f"  Targets keys: {batch[1].keys()}")
    print(f"  Classes shape: {batch[1]['cls'].shape}")
    print(f"  Boxes shape: {batch[1]['box'].shape}")
    print(f"  Indices shape: {batch[1]['idx'].shape}")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
