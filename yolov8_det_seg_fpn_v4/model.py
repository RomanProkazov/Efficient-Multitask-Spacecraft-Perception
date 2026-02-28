#!/usr/bin/env python3
"""YOLOv8 Detection + FPN Segmentation for SPARK 2026 v4.

Based on v3 architecture (stride-4 skip connection for seg).
Default fpn_channels=128 to match 's' backbone capacity.

Outputs:
  - det: training -> list of 3 tensors, eval -> [B, 4+nc, 8400]
  - seg: [B, 2, H, W] segmentation logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SPACECRAFT_CLASSES = [
    'Cheops', 'LisaPathfinder', 'ObservationSat1', 'Proba2', 'Proba3',
    'Proba3ocs', 'Smart1', 'Soho', 'VenusExpress', 'XMM Newton'
]
NUM_CLASSES = len(SPACECRAFT_CLASSES)
NUM_SEG_CLASSES = 2


def yolo_params(version):
    params = {
        'n': (1/3, 1/4, 2.0),
        's': (1/3, 1/2, 2.0),
        'm': (2/3, 3/4, 1.5),
        'l': (1.0, 1.0, 1.0),
        'x': (1.0, 1.25, 1.0),
    }
    return params.get(version, params['n'])


# ---- Building blocks ----

class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, bias=False, groups=g)
        self.bn = nn.BatchNorm2d(c_out, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c_in, c_out, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c_in, c_out, 3, 1, 1)
        self.cv2 = Conv(c_out, c_out, 3, 1, 1)
        self.add = shortcut and c_in == c_out

    def forward(self, x):
        return self.cv2(self.cv1(x)) + x if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    def __init__(self, c_in, c_out, n, shortcut=True):
        super().__init__()
        self.n = n
        self.cv1 = Conv(c_in, c_out, 1, 1, 0)
        self.m = nn.ModuleList([Bottleneck(c_out // 2, c_out // 2, shortcut) for _ in range(n)])
        self.cv2 = Conv((n + 2) * c_out // 2, c_out, 1, 1, 0)

    def forward(self, x):
        x = self.cv1(x)
        x1, x2 = x.chunk(2, dim=1)
        outs = [x1, x2]
        for i in range(self.n):
            x1 = self.m[i](x1)
            outs.insert(0, x1)
        return self.cv2(torch.cat(outs, 1))


class SPPF(nn.Module):
    def __init__(self, c_in, c_out, k=5):
        super().__init__()
        c_h = c_in // 2
        self.cv1 = Conv(c_in, c_h, 1, 1, 0)
        self.cv2 = Conv(4 * c_h, c_out, 1, 1, 0)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))


# ---- Backbone (returns stride-4 features) ----

class Backbone(nn.Module):
    def __init__(self, version='n'):
        super().__init__()
        d, w, r = yolo_params(version)
        self.cv0 = Conv(3, int(64*w), 3, 2, 1)           # stride 2
        self.cv1 = Conv(int(64*w), int(128*w), 3, 2, 1)   # stride 4
        self.c2f_2 = C2f(int(128*w), int(128*w), max(1, int(3*d)), True)  # stride 4
        self.cv3 = Conv(int(128*w), int(256*w), 3, 2, 1)  # stride 8
        self.c2f_4 = C2f(int(256*w), int(256*w), max(1, int(6*d)), True)  # stride 8
        self.cv5 = Conv(int(256*w), int(512*w), 3, 2, 1)  # stride 16
        self.c2f_6 = C2f(int(512*w), int(512*w), max(1, int(6*d)), True)  # stride 16
        self.cv7 = Conv(int(512*w), int(512*w*r), 3, 2, 1)  # stride 32
        self.c2f_8 = C2f(int(512*w*r), int(512*w*r), max(1, int(3*d)), True)
        self.sppf = SPPF(int(512*w*r), int(512*w*r))
        self.s4_channels = int(128*w)
        self.out_channels = [int(256*w), int(512*w), int(512*w*r)]

    def forward(self, x):
        x = self.cv0(x)        # stride 2
        x = self.cv1(x)        # stride 4
        o0 = self.c2f_2(x)     # stride 4 — returned for seg head
        x = self.cv3(o0)       # stride 8
        o1 = self.c2f_4(x)     # stride 8
        x = self.cv5(o1)       # stride 16
        o2 = self.c2f_6(x)     # stride 16
        x = self.cv7(o2)       # stride 32
        x = self.c2f_8(x)
        return o0, o1, o2, self.sppf(x)


# ---- Neck ----

class Neck(nn.Module):
    def __init__(self, version='n'):
        super().__init__()
        d, w, r = yolo_params(version)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.c2f_1 = C2f(int(512*w*(1+r)), int(512*w), max(1, int(3*d)), False)
        self.c2f_2 = C2f(int(768*w), int(256*w), max(1, int(3*d)), False)
        self.cv_1 = Conv(int(256*w), int(256*w), 3, 2, 1)
        self.c2f_3 = C2f(int(768*w), int(512*w), max(1, int(3*d)), False)
        self.cv_2 = Conv(int(512*w), int(512*w), 3, 2, 1)
        self.c2f_4 = C2f(int(512*w*(1+r)), int(512*w*r), max(1, int(3*d)), False)

    def forward(self, p3, p4, p5):
        x = torch.cat([self.up(p5), p4], 1)
        m4 = self.c2f_1(x)
        x = torch.cat([self.up(m4), p3], 1)
        o1 = self.c2f_2(x)
        x = torch.cat([self.cv_1(o1), m4], 1)
        o2 = self.c2f_3(x)
        x = torch.cat([self.cv_2(o2), p5], 1)
        o3 = self.c2f_4(x)
        return o1, o2, o3


# ---- DFL Detection Head ----

class DFL(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(ch, 1, 1, bias=False).requires_grad_(False)
        self.conv.weight.data[:] = torch.arange(ch, dtype=torch.float).view(1, ch, 1, 1)

    def forward(self, x):
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.ch, a).transpose(1, 2).softmax(1)).view(b, 4, a)


class DetHead(nn.Module):
    def __init__(self, version, ch=16, num_classes=NUM_CLASSES):
        super().__init__()
        self.ch = ch
        self.coords = ch * 4
        self.nc = num_classes
        self.no = self.coords + self.nc
        self.stride = torch.zeros(3)

        d, w, r = yolo_params(version)
        channels = [int(256*w), int(512*w), int(512*w*r)]

        self.box = nn.ModuleList()
        self.cls = nn.ModuleList()
        for c_in in channels:
            self.box.append(nn.Sequential(
                Conv(c_in, self.coords, 3, 1, 1),
                Conv(self.coords, self.coords, 3, 1, 1),
                nn.Conv2d(self.coords, self.coords, 1),
            ))
            self.cls.append(nn.Sequential(
                Conv(c_in, self.nc, 3, 1, 1),
                Conv(self.nc, self.nc, 3, 1, 1),
                nn.Conv2d(self.nc, self.nc, 1),
            ))
        self.dfl = DFL()

    def forward(self, x):
        for i in range(len(self.box)):
            x[i] = torch.cat((self.box[i](x[i]), self.cls[i](x[i])), 1)

        if self.training:
            return x

        anchors, strides = (t.transpose(0, 1) for t in self._make_anchors(x))
        x = torch.cat([xi.view(x[0].shape[0], self.no, -1) for xi in x], 2)
        box, cls = x.split((self.coords, self.nc), 1)
        a, b = self.dfl(box).chunk(2, 1)
        a = anchors.unsqueeze(0) - a
        b = anchors.unsqueeze(0) + b
        box = torch.cat(((a + b) / 2, b - a), 1)
        return torch.cat((box * strides, cls.sigmoid()), 1)

    def _make_anchors(self, x, offset=0.5):
        anchors, stride_t = [], []
        dtype, device = x[0].dtype, x[0].device
        for i, s in enumerate(self.stride):
            _, _, h, w = x[i].shape
            sx = torch.arange(w, device=device, dtype=dtype) + offset
            sy = torch.arange(h, device=device, dtype=dtype) + offset
            sy, sx = torch.meshgrid(sy, sx, indexing='ij')
            anchors.append(torch.stack((sx, sy), -1).view(-1, 2))
            stride_t.append(torch.full((h * w, 1), s, dtype=dtype, device=device))
        return torch.cat(anchors), torch.cat(stride_t)


# ---- FPN Segmentation Head (with stride-4 skip connection) ----

class FPNSegHead(nn.Module):
    """Fuse P3+P4+P5 at stride-8, then upsample+cat with stride-4 backbone features."""
    def __init__(self, version='n', num_seg=NUM_SEG_CLASSES, fpn_ch=128):
        super().__init__()
        d, w, r = yolo_params(version)
        s4_ch = int(128*w)  # stride-4 backbone channels

        # Lateral convs for neck outputs (stride 8, 16, 32)
        self.lat3 = Conv(int(256*w), fpn_ch, 1, 1, 0)
        self.lat4 = Conv(int(512*w), fpn_ch, 1, 1, 0)
        self.lat5 = Conv(int(512*w*r), fpn_ch, 1, 1, 0)

        # Fuse P3+P4+P5 at stride-8
        self.fuse = nn.Sequential(
            Conv(3 * fpn_ch, fpn_ch, 3, 1, 1),
            Conv(fpn_ch, fpn_ch, 3, 1, 1),
        )

        # Lateral conv for stride-4 backbone features
        self.lat2 = Conv(s4_ch, fpn_ch, 1, 1, 0)

        # Upsample stride-8 -> stride-4, cat with lat2, refine
        self.up_s8_to_s4 = nn.Sequential(
            nn.ConvTranspose2d(fpn_ch, fpn_ch, 2, 2),
            nn.BatchNorm2d(fpn_ch),
            nn.SiLU(True),
        )
        self.refine = Conv(2 * fpn_ch, fpn_ch, 3, 1, 1)

        # Upsample stride-4 -> stride-2 -> stride-1 + head
        self.up1 = nn.Sequential(nn.ConvTranspose2d(fpn_ch, fpn_ch//2, 2, 2), nn.BatchNorm2d(fpn_ch//2), nn.SiLU(True))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(fpn_ch//2, fpn_ch//4, 2, 2), nn.BatchNorm2d(fpn_ch//4), nn.SiLU(True))
        self.head = nn.Conv2d(fpn_ch // 4, num_seg, 1)

    def forward(self, backbone_s4, p3, p4, p5):
        """
        Args:
            backbone_s4: stride-4 features from backbone (c2f_2 output)
            p3, p4, p5: neck outputs at stride 8, 16, 32
        """
        # Fuse P3+P4+P5 at stride-8
        f3 = self.lat3(p3)
        f4 = F.interpolate(self.lat4(p4), size=f3.shape[2:], mode='bilinear', align_corners=False)
        f5 = F.interpolate(self.lat5(p5), size=f3.shape[2:], mode='bilinear', align_corners=False)
        x = self.fuse(torch.cat([f3, f4, f5], 1))  # stride-8

        # Upsample to stride-4 and fuse with backbone stride-4 features
        x = self.up_s8_to_s4(x)  # stride-4
        s4 = self.lat2(backbone_s4)  # stride-4
        x = self.refine(torch.cat([x, s4], 1))  # stride-4

        # Upsample: stride-4 -> stride-2 -> stride-1
        return self.head(self.up2(self.up1(x)))


# ---- Full Model ----

class YOLOv8DetSeg(nn.Module):
    def __init__(self, version='s', num_classes=NUM_CLASSES, num_seg=NUM_SEG_CLASSES, fpn_channels=128):
        super().__init__()
        self.version = version
        self.backbone = Backbone(version)
        self.neck = Neck(version)
        self.det_head = DetHead(version, num_classes=num_classes)
        self.det_head.stride = torch.tensor([8.0, 16.0, 32.0])
        self.seg_head = FPNSegHead(version, num_seg, fpn_channels)

    def forward(self, x):
        b0, b1, b2, b3 = self.backbone(x)  # b0 is stride-4
        p3, p4, p5 = self.neck(b1, b2, b3)
        det = self.det_head([p3, p4, p5])
        seg = self.seg_head(b0, p3, p4, p5)  # pass stride-4 features
        return det, seg


if __name__ == '__main__':
    for v in ['n', 's']:
        for fpn_ch in [64, 128]:
            print(f"\n--- YOLOv8DetSeg-{v} (v4, fpn_ch={fpn_ch}) ---")
            m = YOLOv8DetSeg(v, fpn_channels=fpn_ch)
            print(f"Params: {sum(p.numel() for p in m.parameters())/1e6:.2f}M")

            x = torch.randn(2, 3, 640, 640)
            m.train()
            det, seg = m(x)
            print(f"Train: det={[d.shape for d in det]}, seg={seg.shape}")

            m.eval()
            with torch.no_grad():
                det, seg = m(x)
            print(f"Eval:  det={det.shape}, seg={seg.shape}")
