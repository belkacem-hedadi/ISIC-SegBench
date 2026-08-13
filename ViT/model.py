import torch.nn as nn
import timm


# ViT segmentation model
class ViTSegmentation(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Load pretrained ViT-Base
        self.vit = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=0  # Remove classification head
        )
        
        # Freeze early layers (optional)
        self._freeze_layers()
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(768, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
        
    def _freeze_layers(self):
        """Freeze first 6 transformer blocks"""
        for name, param in self.vit.named_parameters():
            if 'blocks' in name:
                block_num = int(name.split('.')[1])
                if block_num < 6:  # Freeze first 6 blocks
                    param.requires_grad = False
            elif 'patch_embed' in name or 'pos_embed' in name:
                param.requires_grad = False
    
    def forward(self, x):
        # Extract features from ViT
        features = self.vit.forward_features(x)
        
        # Remove class token and reshape
        features = features[:, 1:]  # Remove class token
        B, N, C = features.shape
        H = W = int(N ** 0.5)
        features = features.permute(0, 2, 1).view(B, C, H, W)
        
        # Decode
        output = self.decoder(features)
        
        return output
