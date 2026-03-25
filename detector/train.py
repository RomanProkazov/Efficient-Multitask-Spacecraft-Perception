"""
Training script for YOLOv8 Detection on SPARK 2026

Based on: https://github.com/jahongir7174/YOLOv8-dfl

Usage:
    python train.py --version n --epochs 100
    python train.py --version s --batch_size 16
"""
import os
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

import torch
import torch.optim as optim

from model import YOLOv8, NUM_CLASSES, SPACECRAFT_CLASSES
from dataset import create_dataloaders
from utils.util import ComputeLoss, AverageMeter


# ============================================
# CONFIGURATION
# ============================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "weights"

# Default training params (same as original notebook)
DEFAULT_PARAMS = {
    'box': 7.5,    # box loss gain
    'cls': 0.5,    # cls loss gain
    'dfl': 1.5,    # dfl loss gain
}


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()

    loss_meter = AverageMeter()
    box_meter = AverageMeter()
    cls_meter = AverageMeter()
    dfl_meter = AverageMeter()

    pbar = tqdm(loader, desc=f'Epoch {epoch}')
    for imgs, targets in pbar:
        imgs = imgs.to(device).float() / 255.0  # normalize to [0, 1]

        # Forward
        outputs = model(imgs)

        # Compute loss
        loss_box, loss_cls, loss_dfl = criterion(outputs, targets)
        loss = loss_box + loss_cls + loss_dfl

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update meters
        batch_size = imgs.size(0)
        loss_meter.update(loss.item(), batch_size)
        box_meter.update(loss_box.item(), batch_size)
        cls_meter.update(loss_cls.item(), batch_size)
        dfl_meter.update(loss_dfl.item(), batch_size)

        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'box': f'{box_meter.avg:.4f}',
            'cls': f'{cls_meter.avg:.4f}',
            'dfl': f'{dfl_meter.avg:.4f}'
        })

    return {
        'loss': loss_meter.avg,
        'box': box_meter.avg,
        'cls': cls_meter.avg,
        'dfl': dfl_meter.avg
    }


def compute_iou_cxcywh(pred, target):
    """Compute IoU between pred and target boxes in normalized cxcywh format."""
    # Convert to xyxy
    p_x1 = pred[0] - pred[2] / 2
    p_y1 = pred[1] - pred[3] / 2
    p_x2 = pred[0] + pred[2] / 2
    p_y2 = pred[1] + pred[3] / 2

    t_x1 = target[0] - target[2] / 2
    t_y1 = target[1] - target[3] / 2
    t_x2 = target[0] + target[2] / 2
    t_y2 = target[1] + target[3] / 2

    # Intersection
    inter_x1 = max(p_x1, t_x1)
    inter_y1 = max(p_y1, t_y1)
    inter_x2 = min(p_x2, t_x2)
    inter_y2 = min(p_y2, t_y2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    # Union
    pred_area = (p_x2 - p_x1) * (p_y2 - p_y1)
    tgt_area = (t_x2 - t_x1) * (t_y2 - t_y1)
    union_area = pred_area + tgt_area - inter_area + 1e-7

    return inter_area / union_area


@torch.no_grad()
def validate(model, loader, criterion, device, input_size=640):
    """Validate the model."""
    model.eval()

    loss_meter = AverageMeter()
    box_meter = AverageMeter()
    cls_meter = AverageMeter()
    dfl_meter = AverageMeter()
    iou_sum = 0.0
    iou_count = 0
    correct = 0
    total = 0

    for imgs, targets in tqdm(loader, desc='Validating'):
        imgs = imgs.to(device).float() / 255.0
        batch_size = imgs.size(0)

        # Forward in eval mode for IoU (returns [B, 14, 8400])
        model.eval()
        pred_output = model(imgs)

        # Forward in train mode for loss (returns list of 3 tensors)
        model.train()
        train_outputs = model(imgs)
        model.eval()

        loss_box, loss_cls, loss_dfl = criterion(train_outputs, targets)
        loss = loss_box + loss_cls + loss_dfl

        loss_meter.update(loss.item(), batch_size)
        box_meter.update(loss_box.item(), batch_size)
        cls_meter.update(loss_cls.item(), batch_size)
        dfl_meter.update(loss_dfl.item(), batch_size)

        # Compute IoU and accuracy per sample
        target_boxes = targets['box']  # [N, 4] normalized cxcywh
        target_cls = targets['cls']    # [N, 1] class indices
        target_idx = targets['idx']    # [N]

        for b in range(batch_size):
            mask = (target_idx == b)
            if mask.sum() == 0:
                continue
            tgt_box = target_boxes[mask][0].tolist()  # First target box
            tgt_cls = int(target_cls[mask][0].item())  # Target class

            # Get best prediction (highest confidence)
            pred = pred_output[b]  # [14, 8400]
            cls_scores = pred[4:, :]  # [10, 8400] class scores
            max_scores, max_cls = cls_scores.max(dim=0)  # [8400], [8400]
            best_idx = max_scores.argmax().item()

            pred_box = pred[:4, best_idx].cpu().tolist()  # [cx, cy, w, h] in pixels
            pred_cls = max_cls[best_idx].item()  # Predicted class

            # Normalize to [0, 1]
            pred_box_norm = [c / input_size for c in pred_box]

            # IoU
            iou = compute_iou_cxcywh(pred_box_norm, tgt_box)
            iou_sum += iou
            iou_count += 1

            # Accuracy
            if pred_cls == tgt_cls:
                correct += 1
            total += 1

    return {
        'loss': loss_meter.avg,
        'box': box_meter.avg,
        'cls': cls_meter.avg,
        'dfl': dfl_meter.avg,
        'iou': iou_sum / max(iou_count, 1),
        'acc': correct / max(total, 1)
    }


def save_checkpoint(model, optimizer, epoch, metrics, config, path):
    """Save checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'config': config
    }, path)


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on SPARK')
    parser.add_argument('--version', type=str, default='n', choices=['n', 's', 'm'],
                        help='YOLOv8 version (n=nano, s=small, m=medium)')
    parser.add_argument('--input_size', type=int, default=640, help='Input image size')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=12, help='DataLoader workers')
    parser.add_argument('--exp_name', type=str, default=None, help='Experiment name')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"YOLOv8 version: {args.version}")
    print(f"Classes: {NUM_CLASSES}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Setup CSV log
    log_dir = os.path.join(OUTPUT_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    exp_suffix = f"_{args.exp_name}" if args.exp_name else ""
    log_path = os.path.join(log_dir, f'yolov8_{args.version}{exp_suffix}.csv')
    log_fields = [
        'epoch', 'lr',
        'train_loss', 'train_box', 'train_cls', 'train_dfl',
        'val_loss', 'val_box', 'val_cls', 'val_dfl', 'val_iou', 'val_acc',
    ]
    # If resuming, append; otherwise overwrite
    log_mode = 'a' if args.resume and os.path.exists(log_path) else 'w'
    log_file = open(log_path, log_mode, newline='')
    log_writer = csv.DictWriter(log_file, fieldnames=log_fields)
    if log_mode == 'w':
        log_writer.writeheader()

    # Create dataloaders
    print("\nLoading datasets...")
    train_loader, val_loader = create_dataloaders(
        data_dir=DATA_DIR,
        input_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Create model
    print(f"\nCreating YOLOv8-{args.version} model...")
    model = YOLOv8(version=args.version, num_classes=NUM_CLASSES)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")

    # Loss function
    criterion = ComputeLoss(model, DEFAULT_PARAMS)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)

    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Resume
    start_epoch = 0
    best_loss = float('inf')
    if args.resume:
        print(f"\nResuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_loss = ckpt['metrics'].get('val_loss', float('inf'))
        # Advance scheduler to match resumed epoch
        for _ in range(start_epoch):
            scheduler.step()

    # Training loop
    print("\nStarting training...")
    print(f"Logging to {log_path}")

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*60}")

        # Train
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch + 1)

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, args.input_size)

        # Update scheduler
        scheduler.step()

        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f} "
              f"(box: {train_metrics['box']:.4f}, cls: {train_metrics['cls']:.4f}, dfl: {train_metrics['dfl']:.4f})")
        print(f"Val   - Loss: {val_metrics['loss']:.4f} "
              f"(box: {val_metrics['box']:.4f}, cls: {val_metrics['cls']:.4f}, dfl: {val_metrics['dfl']:.4f}) "
              f"IoU: {val_metrics['iou']:.4f} Acc: {val_metrics['acc']:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Log to CSV
        log_writer.writerow({
            'epoch': epoch + 1,
            'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
            'train_loss': f"{train_metrics['loss']:.6f}",
            'train_box': f"{train_metrics['box']:.6f}",
            'train_cls': f"{train_metrics['cls']:.6f}",
            'train_dfl': f"{train_metrics['dfl']:.6f}",
            'val_loss': f"{val_metrics['loss']:.6f}",
            'val_box': f"{val_metrics['box']:.6f}",
            'val_cls': f"{val_metrics['cls']:.6f}",
            'val_dfl': f"{val_metrics['dfl']:.6f}",
            'val_iou': f"{val_metrics['iou']:.6f}",
            'val_acc': f"{val_metrics['acc']:.6f}",
        })
        log_file.flush()

        # Save best model
        if val_metrics['loss'] < best_loss:
            best_loss = val_metrics['loss']
            best_path = os.path.join(OUTPUT_DIR, f'best_yolov8_{args.version}{exp_suffix}.pth')
            save_checkpoint(
                model, optimizer, epoch,
                {'train_loss': train_metrics['loss'], 'val_loss': val_metrics['loss']},
                vars(args), best_path
            )
            print(f"  -> New best model saved! (loss: {best_loss:.4f})")

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(OUTPUT_DIR, f'yolov8_{args.version}{exp_suffix}_epoch{epoch+1}.pth')
            save_checkpoint(model, optimizer, epoch, val_metrics, vars(args), ckpt_path)

    # Save final model
    final_path = os.path.join(OUTPUT_DIR, f'final_yolov8_{args.version}{exp_suffix}.pth')
    save_checkpoint(model, optimizer, epoch, val_metrics, vars(args), final_path)

    log_file.close()

    print(f"\nTraining complete!")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Best model saved to: {os.path.join(OUTPUT_DIR, f'best_yolov8_{args.version}{exp_suffix}.pth')}")
    print(f"Training log saved to: {log_path}")


if __name__ == '__main__':
    main()
