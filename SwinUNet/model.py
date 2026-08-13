import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from config import USE_PRETRAINED, IMAGE_SIZE


# SwinUNet Baseline - Swin-Base (88M params, matches ViT-Base 86M)
class SwinUNetBaseline(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()

        # Swin-BASE backbone (matches ViT-Base param count)
        self.backbone = timm.create_model(
            'swin_base_patch4_window7_224',  # ~88M params
            pretrained=USE_PRETRAINED,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )

        # Swin-Base encoder channels: [128, 256, 512, 1024]
        self.encoder_channels = [128, 256, 512, 1024]

        # Decoder channels (symmetric to encoder)
        self.decoder_channels = [512, 256, 128, 64]

        # Decoder blocks
        self.decoder4 = self._make_decoder_block(1024, 512)           # C4: 1024 → 512
        self.decoder3 = self._make_decoder_block(512 + 512, 256)      # up + C3: 512+512 → 256
        self.decoder2 = self._make_decoder_block(256 + 256, 128)      # up + C2: 256+256 → 128
        self.decoder1 = self._make_decoder_block(128 + 128, 64)       # up + C1: 128+128 → 64

        # Final segmentation head
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)
        )

    def _make_decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # Extract features from Swin-Base
        features = self.backbone(x)

        # Convert to channels-first (B,C,H,W) if needed
        processed = []
        for feat in features:
            if feat.ndim == 4 and feat.shape[1] not in self.encoder_channels:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            processed.append(feat)

        f1, f2, f3, f4 = processed  # (B,128,56,56), (B,256,28,28), (B,512,14,14), (B,1024,7,7)

        # Decoder path
        d4 = self.decoder4(f4)                           # (B,512,7,7)
        d4_up = F.interpolate(d4, size=f3.shape[2:], mode='bilinear', align_corners=True)
        d3 = self.decoder3(torch.cat([d4_up, f3], dim=1))  # (B,256,14,14)
        d3_up = F.interpolate(d3, size=f2.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.decoder2(torch.cat([d3_up, f2], dim=1))  # (B,128,28,28)
        d2_up = F.interpolate(d2, size=f1.shape[2:], mode='bilinear', align_corners=True)
        d1 = self.decoder1(torch.cat([d2_up, f1], dim=1))  # (B,64,56,56)

        # Final output
        output = self.final_conv(d1)
        output = F.interpolate(output, size=(IMAGE_SIZE, IMAGE_SIZE),
                               mode='bilinear', align_corners=True)
        return torch.sigmoid(output)
