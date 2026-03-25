"""Training script for the multitask detector-segmenter.

Changes from earlier iterations:
  - DET_WEIGHTS = best_detector_s.pth (trained 's' detector)
  - fpn_channels=128 default (match 's' backbone capacity)
  - CSV logging for paper plots
  - Saves as best_multitask_{version}.pth
  - Dataset from v2 (mild augmentation only)
"""
import os
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

import torch
import torch.optim as optim

from model import YOLOv8DetSeg, NUM_CLASSES, NUM_SEG_CLASSES, SPACECRAFT_CLASSES
from dataset import create_dataloaders
from losses import ComputeDetLoss, BCEDiceLovaszLoss

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "weights"
DET_WEIGHTS = OUTPUT_DIR / "best_detector_s.pth"

DET_PARAMS = {'box': 7.5, 'cls': 0.5, 'dfl': 1.5}


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0
        self.count = 0
        self.avg = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def load_det_pretrained(model, det_ckpt_path, device):
    """Load backbone, neck, and detection head from a detector checkpoint."""
    ckpt = torch.load(det_ckpt_path, map_location=device, weights_only=False)
    src = ckpt['model_state_dict']
    dst = model.state_dict()
    loaded, skipped = 0, 0

    key_map = {}
    for src_key in src:
        if src_key in dst and src[src_key].shape == dst[src_key].shape:
            key_map[src_key] = src_key

        dst_key = src_key
        dst_key = dst_key.replace('backbone.conv_0.', 'backbone.cv0.')
        dst_key = dst_key.replace('backbone.conv_1.', 'backbone.cv1.')
        dst_key = dst_key.replace('backbone.conv_3.', 'backbone.cv3.')
        dst_key = dst_key.replace('backbone.conv_5.', 'backbone.cv5.')
        dst_key = dst_key.replace('backbone.conv_7.', 'backbone.cv7.')
        dst_key = dst_key.replace('head.', 'det_head.')

        if dst_key in dst and src[src_key].shape == dst[dst_key].shape:
            key_map[src_key] = dst_key

    for src_key, dst_key in key_map.items():
        dst[dst_key] = src[src_key]
        loaded += 1

    skipped = len(src) - loaded
    model.load_state_dict(dst)
    print(f"Loaded {loaded} params from det checkpoint ({det_ckpt_path}), skipped {skipped}")
    return model


def compute_seg_iou(pred, target, threshold=0.5):
    """Compute per-class IoU for segmentation."""
    pred = (torch.sigmoid(pred) > threshold).float()
    ious = []
    for c in range(pred.shape[1]):
        inter = (pred[:, c] * target[:, c]).sum()
        union = pred[:, c].sum() + target[:, c].sum() - inter + 1e-6
        ious.append((inter / union).item())
    return ious


def compute_iou_cxcywh(pred, target):
    p_x1, p_y1 = pred[0] - pred[2]/2, pred[1] - pred[3]/2
    p_x2, p_y2 = pred[0] + pred[2]/2, pred[1] + pred[3]/2
    t_x1, t_y1 = target[0] - target[2]/2, target[1] - target[3]/2
    t_x2, t_y2 = target[0] + target[2]/2, target[1] + target[3]/2
    inter = max(0, min(p_x2, t_x2) - max(p_x1, t_x1)) * max(0, min(p_y2, t_y2) - max(p_y1, t_y1))
    union = (p_x2-p_x1)*(p_y2-p_y1) + (t_x2-t_x1)*(t_y2-t_y1) - inter + 1e-7
    return inter / union


def train_one_epoch(model, loader, det_criterion, seg_criterion, optimizer, device, seg_weight, epoch):
    model.train()
    meters = {k: AverageMeter() for k in ['loss', 'det', 'seg', 'box', 'cls', 'dfl']}

    pbar = tqdm(loader, desc=f'Epoch {epoch}')
    for imgs, masks, targets in pbar:
        imgs = imgs.to(device).float() / 255.0
        masks = masks.to(device)

        det_out, seg_out = model(imgs)

        loss_box, loss_cls, loss_dfl = det_criterion(det_out, targets)
        loss_det = loss_box + loss_cls + loss_dfl
        loss_seg = seg_criterion(seg_out, masks)
        loss = loss_det + seg_weight * loss_seg

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = imgs.size(0)
        meters['loss'].update(loss.item(), bs)
        meters['det'].update(loss_det.item(), bs)
        meters['seg'].update(loss_seg.item(), bs)
        meters['box'].update(loss_box.item(), bs)
        meters['cls'].update(loss_cls.item(), bs)
        meters['dfl'].update(loss_dfl.item(), bs)

        pbar.set_postfix(loss=f"{meters['loss'].avg:.4f}",
                         det=f"{meters['det'].avg:.4f}",
                         seg=f"{meters['seg'].avg:.4f}")

    return {k: m.avg for k, m in meters.items()}


@torch.no_grad()
def validate(model, loader, det_criterion, seg_criterion, device, seg_weight, input_size=640):
    model.eval()
    meters = {k: AverageMeter() for k in ['loss', 'det', 'seg']}
    body_ious, panel_ious, bbox_ious = [], [], []
    correct, total = 0, 0

    for imgs, masks, targets in tqdm(loader, desc='Validating'):
        imgs = imgs.to(device).float() / 255.0
        masks = masks.to(device)
        bs = imgs.size(0)

        # Eval mode output for metrics
        model.eval()
        det_eval, seg_eval = model(imgs)

        # Train mode output for loss
        model.train()
        det_train, seg_train = model(imgs)
        model.eval()

        loss_box, loss_cls, loss_dfl = det_criterion(det_train, targets)
        loss_det = loss_box + loss_cls + loss_dfl
        loss_seg = seg_criterion(seg_train, masks)
        loss = loss_det + seg_weight * loss_seg

        meters['loss'].update(loss.item(), bs)
        meters['det'].update(loss_det.item(), bs)
        meters['seg'].update(loss_seg.item(), bs)

        # Seg IoU
        seg_iou = compute_seg_iou(seg_eval, masks)
        body_ious.append(seg_iou[0])
        panel_ious.append(seg_iou[1])

        # Det metrics: best anchor per image
        target_boxes = targets['box']
        target_cls = targets['cls']
        target_idx = targets['idx']

        for b in range(bs):
            mask = (target_idx == b)
            if mask.sum() == 0:
                continue
            tgt_box = target_boxes[mask][0].tolist()
            tgt_cls = int(target_cls[mask][0].item())

            pred = det_eval[b]  # [14, 8400]
            cls_scores = pred[4:]
            max_scores, max_cls = cls_scores.max(dim=0)
            best = max_scores.argmax().item()
            pred_cls = max_cls[best].item()
            pred_box = [c / input_size for c in pred[:4, best].cpu().tolist()]

            bbox_ious.append(compute_iou_cxcywh(pred_box, tgt_box))
            correct += int(pred_cls == tgt_cls)
            total += 1

    import numpy as np
    return {
        'loss': meters['loss'].avg,
        'det_loss': meters['det'].avg,
        'seg_loss': meters['seg'].avg,
        'bbox_iou': np.mean(bbox_ious) if bbox_ious else 0,
        'accuracy': correct / max(total, 1),
        'body_iou': np.mean(body_ious) if body_ious else 0,
        'panel_iou': np.mean(panel_ious) if panel_ious else 0,
        'mean_iou': (np.mean(body_ious) + np.mean(panel_ious)) / 2 if body_ious else 0,
    }


def init_csv_log(path):
    """Initialize CSV log file with header."""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'epoch', 'phase', 'lr',
            'train_loss', 'train_det', 'train_seg', 'train_box', 'train_cls', 'train_dfl',
            'val_loss', 'val_det_loss', 'val_seg_loss',
            'val_bbox_iou', 'val_accuracy', 'val_body_iou', 'val_panel_iou', 'val_mean_iou',
            'combined_metric', 'best_metric',
        ])
    return path


def log_csv_row(path, epoch, phase, lr, train_m, val_m, current, best):
    """Append one row to CSV log."""
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch, phase, f"{lr:.8f}",
            f"{train_m['loss']:.6f}", f"{train_m['det']:.6f}", f"{train_m['seg']:.6f}",
            f"{train_m['box']:.6f}", f"{train_m['cls']:.6f}", f"{train_m['dfl']:.6f}",
            f"{val_m['loss']:.6f}", f"{val_m['det_loss']:.6f}", f"{val_m['seg_loss']:.6f}",
            f"{val_m['bbox_iou']:.6f}", f"{val_m['accuracy']:.6f}",
            f"{val_m['body_iou']:.6f}", f"{val_m['panel_iou']:.6f}", f"{val_m['mean_iou']:.6f}",
            f"{current:.6f}", f"{best:.6f}",
        ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', default='s', choices=['n', 's', 'm'])
    parser.add_argument('--input_size', type=int, default=640)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--seg_weight', type=float, default=2.0)
    parser.add_argument('--fpn_channels', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=12)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--det_pretrained', default=str(DET_WEIGHTS), help='Path to detector checkpoint')
    parser.add_argument('--freeze_det_epochs', type=int, default=0, help='Freeze backbone+neck+det for N epochs')
    parser.add_argument('--seg_finetune_epochs', type=int, default=30,
                        help='After main training, finetune only seg head for N epochs')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--exp_name', default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Data
    train_loader, val_loader = create_dataloaders(
        DATA_DIR, args.input_size, args.batch_size, args.num_workers)
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")

    # Model
    model = YOLOv8DetSeg(args.version, NUM_CLASSES, NUM_SEG_CLASSES, args.fpn_channels)
    if not args.resume:
        if args.det_pretrained and os.path.exists(args.det_pretrained):
            model = load_det_pretrained(model, args.det_pretrained, device)
        else:
            print("No pretrained weights found, training from scratch")
    model = model.to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # Loss
    det_criterion = ComputeDetLoss(model, DET_PARAMS)
    seg_criterion = BCEDiceLovaszLoss()

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # Resume
    start_epoch = 0
    best_metric = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_metric = ckpt.get('best_metric', 0)
        print(f"Resumed from epoch {start_epoch}")

    exp = f"_{args.exp_name}" if args.exp_name else ""
    patience_counter = 0

    # CSV logging
    csv_path = os.path.join(OUTPUT_DIR, f'train_log_multitask_{args.version}{exp}.csv')
    if not args.resume:
        init_csv_log(csv_path)
    print(f"CSV log: {csv_path}")

    # ---- Main training loop ----
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{args.epochs}\n{'='*60}")

        # Freeze detection backbone+neck+det for early epochs
        if epoch < args.freeze_det_epochs:
            for name, p in model.named_parameters():
                if not name.startswith('seg_head'):
                    p.requires_grad_(False)
        elif epoch == args.freeze_det_epochs and args.freeze_det_epochs > 0:
            for p in model.parameters():
                p.requires_grad_(True)
            print("Unfroze all parameters")

        train_m = train_one_epoch(model, train_loader, det_criterion, seg_criterion,
                                   optimizer, device, args.seg_weight, epoch + 1)
        val_m = validate(model, val_loader, det_criterion, seg_criterion,
                         device, args.seg_weight, args.input_size)
        scheduler.step()

        print(f"Train - loss: {train_m['loss']:.4f} (det: {train_m['det']:.4f}, seg: {train_m['seg']:.4f})")
        print(f"Val   - loss: {val_m['loss']:.4f} bbox_iou: {val_m['bbox_iou']:.4f} "
              f"acc: {val_m['accuracy']:.4f} body: {val_m['body_iou']:.4f} "
              f"panel: {val_m['panel_iou']:.4f} mean_iou: {val_m['mean_iou']:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Combined metric: weight detection and segmentation equally
        current = val_m['bbox_iou'] * 0.4 + val_m['mean_iou'] * 0.4 + val_m['accuracy'] * 0.2

        # CSV log
        log_csv_row(csv_path, epoch + 1, 'main', optimizer.param_groups[0]['lr'],
                    train_m, val_m, current, best_metric)

        if current > best_metric:
            best_metric = current
            patience_counter = 0
            path = os.path.join(OUTPUT_DIR, f'best_multitask_{args.version}{exp}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'metrics': val_m,
                'best_metric': best_metric,
                'config': vars(args),
            }, path)
            print(f"  -> New best ({best_metric:.4f}) saved to {path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement")
                break

        if (epoch + 1) % 10 == 0:
            path = os.path.join(OUTPUT_DIR, f'multitask_{args.version}{exp}_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'metrics': val_m,
                'best_metric': best_metric,
                'config': vars(args),
            }, path)

    print(f"\nMain training done. Best metric: {best_metric:.4f}")

    # ---- Seg finetuning phase ----
    if args.seg_finetune_epochs > 0:
        print(f"\n{'='*60}")
        print(f"Seg finetuning: {args.seg_finetune_epochs} epochs (backbone+neck+det frozen)")
        print(f"{'='*60}")

        # Load best checkpoint
        best_path = os.path.join(OUTPUT_DIR, f'best_multitask_{args.version}{exp}.pth')
        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            best_metric = ckpt['best_metric']
            print(f"Loaded best checkpoint (metric={best_metric:.4f})")

        # Freeze everything except seg_head
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith('seg_head'))

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable params (seg head only): {trainable/1e6:.2f}M")

        # New optimizer with lower LR
        seg_optimizer = optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr * 0.1, weight_decay=args.weight_decay
        )
        seg_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            seg_optimizer, T_max=args.seg_finetune_epochs, eta_min=args.lr * 0.001
        )

        patience_counter = 0
        for ft_epoch in range(args.seg_finetune_epochs):
            print(f"\n--- Finetune epoch {ft_epoch+1}/{args.seg_finetune_epochs} ---")

            train_m = train_one_epoch(model, train_loader, det_criterion, seg_criterion,
                                       seg_optimizer, device, args.seg_weight, ft_epoch + 1)
            val_m = validate(model, val_loader, det_criterion, seg_criterion,
                             device, args.seg_weight, args.input_size)
            seg_scheduler.step()

            print(f"Train - loss: {train_m['loss']:.4f} seg: {train_m['seg']:.4f}")
            print(f"Val   - bbox_iou: {val_m['bbox_iou']:.4f} acc: {val_m['accuracy']:.4f} "
                  f"body: {val_m['body_iou']:.4f} panel: {val_m['panel_iou']:.4f} "
                  f"mean_iou: {val_m['mean_iou']:.4f}")
            print(f"LR: {seg_optimizer.param_groups[0]['lr']:.6f}")

            current = val_m['bbox_iou'] * 0.4 + val_m['mean_iou'] * 0.4 + val_m['accuracy'] * 0.2

            # CSV log
            log_csv_row(csv_path, args.epochs + ft_epoch + 1, 'finetune',
                        seg_optimizer.param_groups[0]['lr'], train_m, val_m, current, best_metric)

            if current > best_metric:
                best_metric = current
                patience_counter = 0
                path = os.path.join(OUTPUT_DIR, f'best_multitask_{args.version}{exp}.pth')
                torch.save({
                    'epoch': args.epochs + ft_epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': seg_optimizer.state_dict(),
                    'scheduler_state_dict': seg_scheduler.state_dict(),
                    'metrics': val_m,
                    'best_metric': best_metric,
                    'config': vars(args),
                }, path)
                print(f"  -> New best ({best_metric:.4f}) saved to {path}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"Finetune early stopping after {args.patience} epochs")
                    break

        # Unfreeze all for future use
        for p in model.parameters():
            p.requires_grad_(True)

        print(f"\nSeg finetuning done. Best metric: {best_metric:.4f}")

    print(f"\nAll done. Best metric: {best_metric:.4f}")


if __name__ == '__main__':
    main()
