import torch
import torch.nn as nn


# Load pre-trained U-Net model
def get_pretrained_unet():
    """Load a pre-trained U-Net model"""
    try:
        # Try to use segmentation_models_pytorch for pre-trained models
        import segmentation_models_pytorch as smp
        
        print("Loading pre-trained U-Net from segmentation_models_pytorch...")
        
        # Create U-Net with EfficientNet-B0 backbone (pre-trained on ImageNet)
        model = smp.Unet(
            encoder_name="efficientnet-b0",      # Pre-trained encoder
            encoder_weights="imagenet",          # Use ImageNet pre-trained weights
            in_channels=3,                       # RGB images
            classes=1,                           # Binary segmentation
            activation='sigmoid',                # Sigmoid for binary segmentation
        )
        
        print("✓ Loaded pre-trained U-Net with EfficientNet-B0 encoder")
        return model
        
    except ImportError:
        print("segmentation_models_pytorch not installed. Trying alternative...")
        print("To install: pip install segmentation-models-pytorch")
        
        # Alternative: Use a simple CNN encoder-decoder as fallback
        print("Using simple CNN architecture (not pre-trained)...")
        
        class SimpleUNet(nn.Module):
            def __init__(self, n_channels=3, n_classes=1):
                super(SimpleUNet, self).__init__()
                
                # Encoder (downsampling)
                self.enc1 = nn.Sequential(
                    nn.Conv2d(n_channels, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True)
                )
                self.pool1 = nn.MaxPool2d(2)
                
                self.enc2 = nn.Sequential(
                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(128, 128, 3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True)
                )
                self.pool2 = nn.MaxPool2d(2)
                
                self.enc3 = nn.Sequential(
                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True)
                )
                self.pool3 = nn.MaxPool2d(2)
                
                # Bottleneck
                self.bottleneck = nn.Sequential(
                    nn.Conv2d(256, 512, 3, padding=1),
                    nn.BatchNorm2d(512),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(512, 512, 3, padding=1),
                    nn.BatchNorm2d(512),
                    nn.ReLU(inplace=True)
                )
                
                # Decoder (upsampling)
                self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
                self.dec3 = nn.Sequential(
                    nn.Conv2d(512, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True)
                )
                
                self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
                self.dec2 = nn.Sequential(
                    nn.Conv2d(256, 128, 3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(128, 128, 3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True)
                )
                
                self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
                self.dec1 = nn.Sequential(
                    nn.Conv2d(128, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True)
                )
                
                # Output layer
                self.outc = nn.Conv2d(64, n_classes, 1)
                
            def forward(self, x):
                # Encoder
                enc1 = self.enc1(x)
                enc2 = self.enc2(self.pool1(enc1))
                enc3 = self.enc3(self.pool2(enc2))
                
                # Bottleneck
                bottleneck = self.bottleneck(self.pool3(enc3))
                
                # Decoder with skip connections
                dec3 = self.up3(bottleneck)
                dec3 = torch.cat([dec3, enc3], dim=1)
                dec3 = self.dec3(dec3)
                
                dec2 = self.up2(dec3)
                dec2 = torch.cat([dec2, enc2], dim=1)
                dec2 = self.dec2(dec2)
                
                dec1 = self.up1(dec2)
                dec1 = torch.cat([dec1, enc1], dim=1)
                dec1 = self.dec1(dec1)
                
                # Output
                out = self.outc(dec1)
                return torch.sigmoid(out)
        
        return SimpleUNet()
