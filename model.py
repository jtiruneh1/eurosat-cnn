"""A small CNN written from scratch (no pretrained weights)."""
import torch
from torch import nn


class ConvBlock(nn.Module):
    """Two 3x3 convolutions followed by 2x2 max pooling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.layers(x)


class EuroSATCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),     # 64 -> 32
            ConvBlock(32, 64),    # 32 -> 16
            ConvBlock(64, 128),   # 16 -> 8
            ConvBlock(128, 256),  # 8 -> 4
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


if __name__ == "__main__":
    model = EuroSATCNN()
    print(model(torch.randn(2, 3, 64, 64)).shape)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
