"""
YOLOv8 Detection Model from Scratch

Based on: https://github.com/jahongir7174/YOLOv8-dfl/tree/master

Architecture:
- Backbone: CSPDarknet
- Neck: FPN (Feature Pyramid Network)
- Head: Detection head with DFL (Distribution Focal Loss)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================
# SPACECRAFT CLASSES
# ============================================
SPACECRAFT_CLASSES = [
    'Cheops', 'LisaPathfinder', 'ObservationSat1', 'Proba2', 'Proba3',
    'Proba3ocs', 'Smart1', 'Soho', 'VenusExpress', 'XMM Newton'
]
NUM_CLASSES = len(SPACECRAFT_CLASSES)


# ============================================
# YOLO VERSION PARAMETERS
# ============================================
def yolo_params(version):
    """Get depth, width, ratio multipliers for YOLO version."""
    params = {
        'n': (1/3, 1/4, 2.0),   # nano
        's': (1/3, 1/2, 2.0),   # small
        'm': (2/3, 3/4, 1.5),   # medium
        'l': (1.0, 1.0, 1.0),   # large
        'x': (1.0, 1.25, 1.0),  # xlarge
    }
    return params.get(version, params['n'])


# ============================================
# BASIC BUILDING BLOCKS
# ============================================
class Conv(nn.Module):
    """Standard Conv2d + BatchNorm + SiLU activation."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, activation=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if activation else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Bottleneck block with optional shortcut."""
    def __init__(self, in_channels, out_channels, shortcut=True):
        super().__init__()
        self.conv1 = Conv(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = Conv(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.shortcut = shortcut and in_channels == out_channels

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return out + x if self.shortcut else out


class C2f(nn.Module):
    """Cross-stage partial bottleneck with 2 convolutions."""
    def __init__(self, in_channels, out_channels, num_bottlenecks, shortcut=True):
        super().__init__()
        self.mid_channels = out_channels // 2
        self.num_bottlenecks = num_bottlenecks

        self.conv1 = Conv(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.m = nn.ModuleList([
            Bottleneck(self.mid_channels, self.mid_channels, shortcut)
            for _ in range(num_bottlenecks)
        ])
        self.conv2 = Conv((num_bottlenecks + 2) * out_channels // 2, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.conv1(x)
        x1, x2 = x.chunk(2, dim=1)
        outputs = [x1, x2]

        for i in range(self.num_bottlenecks):
            x1 = self.m[i](x1)
            outputs.insert(0, x1)

        return self.conv2(torch.cat(outputs, dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling Fast."""
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = Conv(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = Conv(4 * hidden_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x):
        x = self.conv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.conv2(torch.cat([x, y1, y2, y3], dim=1))


class Upsample(nn.Module):
    """Nearest-neighbor upsampling."""
    def __init__(self, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')


# ============================================
# YOLO BACKBONE
# ============================================
class Backbone(nn.Module):
    """YOLO CSPDarknet Backbone."""
    def __init__(self, version='n', in_channels=3):
        super().__init__()
        d, w, r = yolo_params(version)

        # Stem
        self.conv_0 = Conv(in_channels, int(64*w), kernel_size=3, stride=2, padding=1)
        self.conv_1 = Conv(int(64*w), int(128*w), kernel_size=3, stride=2, padding=1)

        # Stage 1
        self.c2f_2 = C2f(int(128*w), int(128*w), num_bottlenecks=max(1, int(3*d)), shortcut=True)

        # Stage 2
        self.conv_3 = Conv(int(128*w), int(256*w), kernel_size=3, stride=2, padding=1)
        self.c2f_4 = C2f(int(256*w), int(256*w), num_bottlenecks=max(1, int(6*d)), shortcut=True)

        # Stage 3
        self.conv_5 = Conv(int(256*w), int(512*w), kernel_size=3, stride=2, padding=1)
        self.c2f_6 = C2f(int(512*w), int(512*w), num_bottlenecks=max(1, int(6*d)), shortcut=True)

        # Stage 4
        self.conv_7 = Conv(int(512*w), int(512*w*r), kernel_size=3, stride=2, padding=1)
        self.c2f_8 = C2f(int(512*w*r), int(512*w*r), num_bottlenecks=max(1, int(3*d)), shortcut=True)

        # SPPF
        self.sppf = SPPF(int(512*w*r), int(512*w*r))

        # Store channel info
        self.out_channels = [int(256*w), int(512*w), int(512*w*r)]

    def forward(self, x):
        x = self.conv_0(x)
        x = self.conv_1(x)
        x = self.c2f_2(x)

        x = self.conv_3(x)
        out1 = self.c2f_4(x)  # stride 8

        x = self.conv_5(out1)
        out2 = self.c2f_6(x)  # stride 16

        x = self.conv_7(out2)
        x = self.c2f_8(x)
        out3 = self.sppf(x)   # stride 32

        return out1, out2, out3


# ============================================
# YOLO NECK (FPN)
# ============================================
class Neck(nn.Module):
    """YOLO FPN Neck for multi-scale feature fusion."""
    def __init__(self, version='n'):
        super().__init__()
        d, w, r = yolo_params(version)

        self.up = Upsample()

        # Top-down pathway
        self.c2f_1 = C2f(int(512*w*(1+r)), int(512*w), num_bottlenecks=max(1, int(3*d)), shortcut=False)
        self.c2f_2 = C2f(int(768*w), int(256*w), num_bottlenecks=max(1, int(3*d)), shortcut=False)

        # Bottom-up pathway
        self.cv_1 = Conv(int(256*w), int(256*w), kernel_size=3, stride=2, padding=1)
        self.c2f_3 = C2f(int(768*w), int(512*w), num_bottlenecks=max(1, int(3*d)), shortcut=False)

        self.cv_2 = Conv(int(512*w), int(512*w), kernel_size=3, stride=2, padding=1)
        self.c2f_4 = C2f(int(512*w*(1+r)), int(512*w*r), num_bottlenecks=max(1, int(3*d)), shortcut=False)

        # Store channel info
        self.out_channels = [int(256*w), int(512*w), int(512*w*r)]

    def forward(self, x_res_1, x_res_2, x):
        res_1 = x

        # Top-down
        x = self.up(x)
        x = torch.cat([x, x_res_2], dim=1)
        res_2 = self.c2f_1(x)

        x = self.up(res_2)
        x = torch.cat([x, x_res_1], dim=1)
        out_1 = self.c2f_2(x)  # stride 8

        # Bottom-up
        x = self.cv_1(out_1)
        x = torch.cat([x, res_2], dim=1)
        out_2 = self.c2f_3(x)  # stride 16

        x = self.cv_2(out_2)
        x = torch.cat([x, res_1], dim=1)
        out_3 = self.c2f_4(x)  # stride 32

        return out_1, out_2, out_3


# ============================================
# DFL (Distribution Focal Loss)
# ============================================
class DFL(nn.Module):
    """Distribution Focal Loss for refined bbox coordinates."""
    def __init__(self, ch=16):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(ch, 1, kernel_size=1, bias=False).requires_grad_(False)
        x = torch.arange(ch, dtype=torch.float).view(1, ch, 1, 1)
        self.conv.weight.data[:] = nn.Parameter(x)

    def forward(self, x):
        b, c, a = x.shape
        x = x.view(b, 4, self.ch, a).transpose(1, 2)
        x = x.softmax(1)
        x = self.conv(x)
        return x.view(b, 4, a)


# ============================================
# DETECTION HEAD
# ============================================
class Head(nn.Module):
    """YOLOv8 Detection Head with DFL."""
    def __init__(self, version, ch=16, num_classes=NUM_CLASSES):
        super().__init__()
        self.ch = ch
        self.coordinates = self.ch * 4
        self.nc = num_classes
        self.no = self.coordinates + self.nc

        self.stride = torch.zeros(3)

        d, w, r = yolo_params(version)

        # Box regression branches
        self.box = nn.ModuleList([
            nn.Sequential(
                Conv(int(256*w), self.coordinates, kernel_size=3, stride=1, padding=1),
                Conv(self.coordinates, self.coordinates, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.coordinates, self.coordinates, kernel_size=1, stride=1)
            ),
            nn.Sequential(
                Conv(int(512*w), self.coordinates, kernel_size=3, stride=1, padding=1),
                Conv(self.coordinates, self.coordinates, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.coordinates, self.coordinates, kernel_size=1, stride=1)
            ),
            nn.Sequential(
                Conv(int(512*w*r), self.coordinates, kernel_size=3, stride=1, padding=1),
                Conv(self.coordinates, self.coordinates, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.coordinates, self.coordinates, kernel_size=1, stride=1)
            )
        ])

        # Classification branches
        self.cls = nn.ModuleList([
            nn.Sequential(
                Conv(int(256*w), self.nc, kernel_size=3, stride=1, padding=1),
                Conv(self.nc, self.nc, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.nc, self.nc, kernel_size=1, stride=1)
            ),
            nn.Sequential(
                Conv(int(512*w), self.nc, kernel_size=3, stride=1, padding=1),
                Conv(self.nc, self.nc, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.nc, self.nc, kernel_size=1, stride=1)
            ),
            nn.Sequential(
                Conv(int(512*w*r), self.nc, kernel_size=3, stride=1, padding=1),
                Conv(self.nc, self.nc, kernel_size=3, stride=1, padding=1),
                nn.Conv2d(self.nc, self.nc, kernel_size=1, stride=1)
            )
        ])

        # DFL
        self.dfl = DFL()

    def forward(self, x):
        for i in range(len(self.box)):
            box = self.box[i](x[i])
            cls = self.cls[i](x[i])
            x[i] = torch.cat((box, cls), dim=1)

        if self.training:
            return x

        # Inference
        anchors, strides = (i.transpose(0, 1) for i in self.make_anchors(x, self.stride))
        x = torch.cat([i.view(x[0].shape[0], self.no, -1) for i in x], dim=2)
        box, cls = x.split(split_size=(4 * self.ch, self.nc), dim=1)

        a, b = self.dfl(box).chunk(2, 1)
        a = anchors.unsqueeze(0) - a
        b = anchors.unsqueeze(0) + b
        box = torch.cat(tensors=((a + b) / 2, b - a), dim=1)

        return torch.cat(tensors=(box * strides, cls.sigmoid()), dim=1)

    def make_anchors(self, x, strides, offset=0.5):
        anchor_tensor, stride_tensor = [], []
        dtype, device = x[0].dtype, x[0].device
        for i, stride in enumerate(strides):
            _, _, h, w = x[i].shape
            sx = torch.arange(end=w, device=device, dtype=dtype) + offset
            sy = torch.arange(end=h, device=device, dtype=dtype) + offset
            sy, sx = torch.meshgrid(sy, sx, indexing='ij')
            anchor_tensor.append(torch.stack((sx, sy), -1).view(-1, 2))
            stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
        return torch.cat(anchor_tensor), torch.cat(stride_tensor)


# ============================================
# FULL YOLO MODEL
# ============================================
class YOLOv8(nn.Module):
    """Complete YOLOv8 Detection Model."""
    def __init__(self, version='n', num_classes=NUM_CLASSES):
        super().__init__()
        self.version = version
        self.num_classes = num_classes

        self.backbone = Backbone(version)
        self.neck = Neck(version)
        self.head = Head(version, num_classes=num_classes)

        # Initialize strides
        self.head.stride = torch.tensor([8.0, 16.0, 32.0])

    def forward(self, x):
        x = self.backbone(x)
        x = self.neck(x[0], x[1], x[2])
        return self.head(list(x))


# ============================================
# MODEL VARIANTS
# ============================================
def yolov8_nano(num_classes=NUM_CLASSES):
    return YOLOv8('n', num_classes)


def yolov8_small(num_classes=NUM_CLASSES):
    return YOLOv8('s', num_classes)


if __name__ == "__main__":
    print("=" * 60)
    print("YOLOv8 Detection Model Test")
    print("=" * 60)

    for version in ['n', 's']:
        print(f"\n--- Version: {version} ---")
        model = YOLOv8(version, num_classes=NUM_CLASSES)

        total_params = sum(p.numel() for p in model.parameters())
        backbone_params = sum(p.numel() for p in model.backbone.parameters())
        neck_params = sum(p.numel() for p in model.neck.parameters())
        head_params = sum(p.numel() for p in model.head.parameters())

        print(f"Total parameters:  {total_params / 1e6:.2f}M")
        print(f"  Backbone:        {backbone_params / 1e6:.2f}M")
        print(f"  Neck:            {neck_params / 1e6:.2f}M")
        print(f"  Head:            {head_params / 1e6:.2f}M")

        # Test forward pass (training mode)
        x = torch.randn(2, 3, 640, 640)
        model.train()
        outputs = model(x)
        print(f"\nTraining mode output shapes:")
        for i, out in enumerate(outputs):
            print(f"  Scale {i}: {out.shape}")

        # Test forward pass (inference mode)
        model.eval()
        with torch.no_grad():
            output = model(x)
        print(f"\nInference mode output shape: {output.shape}")
        print(f"  Format: [batch, 4 + num_classes, num_anchors]")

    print("\n" + "=" * 60)
    print(f"Spacecraft classes ({NUM_CLASSES}): {SPACECRAFT_CLASSES}")
    print("=" * 60)
