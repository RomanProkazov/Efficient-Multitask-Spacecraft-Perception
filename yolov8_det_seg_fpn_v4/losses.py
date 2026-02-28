#!/usr/bin/env python3
"""Loss functions for YOLOv8DetSeg v4.

Same as v3:
  - Lovász hinge loss (directly optimizes IoU)
  - BCEDiceLovaszLoss: 0.3*BCE + 0.3*Dice + 0.4*Lovász
  - Detection loss unchanged
"""
import math
import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import cross_entropy


# ---- Segmentation losses ----

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        inter = (pred * target).sum()
        return 1 - (2 * inter + self.smooth) / (pred.sum() + target.sum() + self.smooth)


def lovasz_grad(gt_sorted):
    """Compute gradient of the Lovász extension w.r.t sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_hinge_flat(logits, labels):
    """Binary Lovász hinge loss (flat tensors).

    Args:
        logits: [P] Variable, logits at each prediction (between -inf and +inf)
        labels: [P] Tensor, binary ground truth labels (0 or 1)
    """
    if len(labels) == 0:
        return logits.sum() * 0.0
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    perm = perm.data
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    loss = torch.dot(F.relu(errors_sorted), grad)
    return loss


class LovaszLoss(nn.Module):
    """Lovász hinge loss for binary segmentation (per-channel, averaged)."""
    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C, H, W] raw logits
            targets: [B, C, H, W] binary targets
        """
        losses = []
        for c in range(logits.shape[1]):
            lg = logits[:, c].reshape(-1)
            tg = targets[:, c].reshape(-1)
            losses.append(lovasz_hinge_flat(lg, tg))
        return sum(losses) / len(losses)


class BCEDiceLovaszLoss(nn.Module):
    """v3/v4 seg loss: 0.3*BCE + 0.3*Dice + 0.4*Lovász."""
    def __init__(self, bce_w=0.3, dice_w=0.3, lovasz_w=0.4):
        super().__init__()
        self.bce_w = bce_w
        self.dice_w = dice_w
        self.lovasz_w = lovasz_w
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.lovasz = LovaszLoss()

    def forward(self, pred, target):
        loss_bce = self.bce(pred, target)
        loss_dice = self.dice(torch.sigmoid(pred), target)
        loss_lovasz = self.lovasz(pred, target)
        return self.bce_w * loss_bce + self.dice_w * loss_dice + self.lovasz_w * loss_lovasz


# ---- Detection losses (unchanged) ----

def wh2xy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else numpy.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def make_anchors(x, strides, offset=0.5):
    anchor_t, stride_t = [], []
    dtype, device = x[0].dtype, x[0].device
    for i, stride in enumerate(strides):
        _, _, h, w = x[i].shape
        sx = torch.arange(w, device=device, dtype=dtype) + offset
        sy = torch.arange(h, device=device, dtype=dtype) + offset
        sy, sx = torch.meshgrid(sy, sx)
        anchor_t.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_t.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_t), torch.cat(stride_t)


def compute_iou(box1, box2, eps=1e-7):
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


class Assigner(nn.Module):
    def __init__(self, nc=80, top_k=13, alpha=1.0, beta=6.0, eps=1e-9):
        super().__init__()
        self.top_k = top_k
        self.nc = nc
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        bs = pd_scores.size(0)
        n_max = gt_bboxes.size(1)
        if n_max == 0:
            device = gt_bboxes.device
            return (torch.zeros_like(pd_bboxes), torch.zeros_like(pd_scores),
                    torch.zeros_like(pd_scores[..., 0]))

        na = pd_bboxes.shape[-2]
        shape = gt_bboxes.shape
        lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)
        mask_in = torch.cat((anc_points[None] - lt, rb - anc_points[None]), dim=2)
        mask_in = mask_in.view(shape[0], shape[1], na, -1).amin(3).gt_(self.eps)

        gt_mask = (mask_in * mask_gt).bool()
        overlaps = torch.zeros([bs, n_max, na], dtype=pd_bboxes.dtype, device=pd_bboxes.device)
        bbox_scores = torch.zeros([bs, n_max, na], dtype=pd_scores.dtype, device=pd_scores.device)

        ind = torch.zeros([2, bs, n_max], dtype=torch.long)
        ind[0] = torch.arange(bs).view(-1, 1).expand(-1, n_max)
        ind[1] = gt_labels.squeeze(-1)
        bbox_scores[gt_mask] = pd_scores[ind[0], :, ind[1]][gt_mask]

        pd_boxes = pd_bboxes.unsqueeze(1).expand(-1, n_max, -1, -1)[gt_mask]
        gt_boxes = gt_bboxes.unsqueeze(2).expand(-1, -1, na, -1)[gt_mask]
        overlaps[gt_mask] = compute_iou(gt_boxes, pd_boxes).squeeze(-1).clamp_(0)

        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)

        top_k_mask = mask_gt.expand(-1, -1, self.top_k).bool()
        top_k_metrics, top_k_idx = torch.topk(align_metric, self.top_k, dim=-1, largest=True)
        top_k_idx.masked_fill_(~top_k_mask, 0)

        mask_top = torch.zeros(align_metric.shape, dtype=torch.int8, device=top_k_idx.device)
        ones = torch.ones_like(top_k_idx[:, :, :1], dtype=torch.int8)
        for k in range(self.top_k):
            mask_top.scatter_add_(-1, top_k_idx[:, :, k:k+1], ones)
        mask_top.masked_fill_(mask_top > 1, 0)
        mask_pos = mask_top.to(align_metric.dtype) * mask_in * mask_gt

        fg_mask = mask_pos.sum(-2)
        if fg_mask.max() > 1:
            mask_multi = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max, -1)
            max_idx = overlaps.argmax(1)
            is_max = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=mask_pos.device)
            is_max.scatter_(1, max_idx.unsqueeze(1), 1)
            mask_pos = torch.where(mask_multi, is_max, mask_pos).float()
            fg_mask = mask_pos.sum(-2)
        tgt_gt_idx = mask_pos.argmax(-2)

        index = torch.arange(bs, dtype=torch.int64, device=gt_labels.device)[..., None]
        tgt_index = tgt_gt_idx + index * n_max
        tgt_labels = gt_labels.long().flatten()[tgt_index]
        tgt_bboxes = gt_bboxes.view(-1, gt_bboxes.shape[-1])[tgt_index]
        tgt_labels.clamp_(0)

        tgt_scores = torch.zeros((tgt_labels.shape[0], tgt_labels.shape[1], self.nc),
                                 dtype=torch.int64, device=tgt_labels.device)
        tgt_scores.scatter_(2, tgt_labels.unsqueeze(-1), 1)
        fg_scores_mask = fg_mask[:, :, None].repeat(1, 1, self.nc)
        tgt_scores = torch.where(fg_scores_mask > 0, tgt_scores, 0)

        align_metric *= mask_pos
        pos_align = align_metric.amax(-1, keepdim=True)
        pos_overlaps = (overlaps * mask_pos).amax(-1, keepdim=True)
        norm = (align_metric * pos_overlaps / (pos_align + self.eps)).amax(-2).unsqueeze(-1)
        tgt_scores = tgt_scores * norm

        return tgt_bboxes, tgt_scores, fg_mask.bool()


class BoxLoss(nn.Module):
    def __init__(self, dfl_ch):
        super().__init__()
        self.dfl_ch = dfl_ch

    def forward(self, pred_dist, pred_bboxes, anchor_points, tgt_bboxes, tgt_scores, tgt_scores_sum, fg_mask):
        weight = torch.masked_select(tgt_scores.sum(-1), fg_mask).unsqueeze(-1)
        iou = compute_iou(pred_bboxes[fg_mask], tgt_bboxes[fg_mask])
        loss_box = ((1.0 - iou) * weight).sum() / tgt_scores_sum

        a, b = tgt_bboxes.chunk(2, -1)
        target = torch.cat((anchor_points - a, b - anchor_points), -1).clamp(0, self.dfl_ch - 0.01)
        loss_dfl = self._df_loss(pred_dist[fg_mask].view(-1, self.dfl_ch + 1), target[fg_mask])
        loss_dfl = (loss_dfl * weight).sum() / tgt_scores_sum
        return loss_box, loss_dfl

    @staticmethod
    def _df_loss(pred_dist, target):
        tl = target.long()
        tr = tl + 1
        wl = tr - target
        wr = 1 - wl
        l = cross_entropy(pred_dist, tl.view(-1), reduction='none').view(tl.shape)
        r = cross_entropy(pred_dist, tr.view(-1), reduction='none').view(tl.shape)
        return (l * wl + r * wr).mean(-1, keepdim=True)


class ComputeDetLoss:
    """Detection loss: CIoU + DFL + BCE with anchor assignment."""
    def __init__(self, model, params):
        if hasattr(model, 'module'):
            model = model.module
        device = next(model.parameters()).device
        m = model.det_head

        self.params = params
        self.stride = m.stride
        self.nc = m.nc
        self.no = m.no
        self.reg_max = m.ch
        self.device = device

        self.box_loss = BoxLoss(m.ch - 1).to(device)
        self.cls_loss = nn.BCEWithLogitsLoss(reduction='none')
        self.assigner = Assigner(nc=self.nc, top_k=10, alpha=0.5, beta=6.0)
        self.project = torch.arange(m.ch, dtype=torch.float, device=device)

    def box_decode(self, anchor_points, pred_dist):
        b, a, c = pred_dist.shape
        pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.project.type(pred_dist.dtype))
        lt, rb = pred_dist.chunk(2, -1)
        return torch.cat((anchor_points - lt, anchor_points + rb), -1)

    def __call__(self, outputs, targets):
        x = torch.cat([i.view(outputs[0].shape[0], self.no, -1) for i in outputs], dim=2)
        pred_distri, pred_scores = x.split((self.reg_max * 4, self.nc), dim=1)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        bs = pred_scores.shape[0]
        input_size = torch.tensor(outputs[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(outputs, self.stride, offset=0.5)

        idx = targets['idx'].view(-1, 1)
        cls = targets['cls'].view(-1, 1)
        box = targets['box']
        tgts = torch.cat((idx, cls, box), 1).to(self.device)

        if tgts.shape[0] == 0:
            gt = torch.zeros(bs, 0, 5, device=self.device)
        else:
            i = tgts[:, 0]
            _, counts = i.unique(return_counts=True)
            gt = torch.zeros(bs, counts.max(), 5, device=self.device)
            for j in range(bs):
                matches = i == j
                n = matches.sum()
                if n:
                    gt[j, :n] = tgts[matches, 1:]
            x = gt[..., 1:5].mul_(input_size[[1, 0, 1, 0]])
            y = torch.empty_like(x)
            dw = x[..., 2] / 2
            dh = x[..., 3] / 2
            y[..., 0] = x[..., 0] - dw
            y[..., 1] = x[..., 1] - dh
            y[..., 2] = x[..., 0] + dw
            y[..., 3] = x[..., 1] + dh
            gt[..., 1:5] = y

        gt_labels, gt_bboxes = gt.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        pred_bboxes = self.box_decode(anchor_points, pred_distri)
        assigned = self.assigner(pred_scores.detach().sigmoid(),
                                 (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
                                 anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)
        tgt_bboxes, tgt_scores, fg_mask = assigned
        tgt_scores_sum = max(tgt_scores.sum(), 1)

        loss_cls = self.cls_loss(pred_scores, tgt_scores.to(dtype)).sum() / tgt_scores_sum

        loss_box = torch.zeros(1, device=self.device)
        loss_dfl = torch.zeros(1, device=self.device)
        if fg_mask.sum():
            tgt_bboxes /= stride_tensor
            loss_box, loss_dfl = self.box_loss(pred_distri, pred_bboxes, anchor_points,
                                                tgt_bboxes, tgt_scores, tgt_scores_sum, fg_mask)

        loss_box *= self.params['box']
        loss_cls *= self.params['cls']
        loss_dfl *= self.params['dfl']

        return loss_box, loss_cls, loss_dfl
