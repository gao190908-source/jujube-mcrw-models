import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


class CanopyAxisUNet(nn.Module):
    def __init__(self):
        super().__init__()
        enc = resnet18(weights=None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.e1 = enc.layer1
        self.e2 = enc.layer2
        self.e3 = enc.layer3
        self.e4 = enc.layer4

        self.d3 = ConvBlock(768, 256)
        self.d2 = ConvBlock(384, 128)
        self.d1 = ConvBlock(192, 64)
        self.d0 = ConvBlock(128, 32)

        self.canopy_head = nn.Conv2d(32, 1, kernel_size=1)
        self.axis_head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.e1(self.pool(s0))
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        z = self.e4(s3)

        z = self.d3(torch.cat([F.interpolate(z, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        z = self.d2(torch.cat([F.interpolate(z, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        z = self.d1(torch.cat([F.interpolate(z, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        z = self.d0(torch.cat([F.interpolate(z, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        z = F.interpolate(z, size=(h, w), mode="bilinear", align_corners=False)

        return {
            "canopy_logits": self.canopy_head(z),
            "axis_logits": self.axis_head(z),
        }
