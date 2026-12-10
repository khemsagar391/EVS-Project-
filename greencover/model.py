"""Segmentation models: pretrained U-Net (ResNet/MiT/etc.) and legacy from-scratch U-Net."""
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """From-scratch U-Net (kept for lightweight baseline and unit tests)."""

    def __init__(self, in_channels=3, out_channels=1, base_channels=16):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        c5 = base_channels * 16
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c4, c5)
        self.up4 = nn.ConvTranspose2d(c5, c4, 2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)
        self.head = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_model(arch="unet_resnet34", num_classes=5, pretrained=True, base_channels=16):
    """Build either a pretrained smp U-Net/UnetPlusPlus or the from-scratch UNet."""
    if arch == "scratch":
        return UNet(in_channels=3, out_channels=num_classes, base_channels=int(base_channels))
    weights = "imagenet" if pretrained else None
    if arch.startswith("unetpp_"):
        encoder = arch.removeprefix("unetpp_")
        return smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=num_classes,
        )
    if arch.startswith("unet_"):
        encoder = arch.removeprefix("unet_")
        return smp.Unet(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=num_classes,
        )
    raise ValueError(f"Unknown architecture: {arch}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, config, metrics):
    """Save weights plus the config needed to rebuild the model. No pickled code."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config, "metrics": metrics},
        path,
    )


def load_model(path, device="cpu"):
    """Rebuild a segmentation model from a checkpoint written by save_checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    arch = cfg.get("arch", "scratch")
    num_classes = int(cfg.get("num_classes", 1))
    base_channels = int(cfg.get("base_channels", 16))
    model = build_model(
        arch=arch,
        num_classes=num_classes,
        pretrained=False,
        base_channels=base_channels,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt
