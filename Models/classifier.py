import torch
import torch.nn as nn


class MaskOnlyEncoder(nn.Module):
    """
    Lightweight CNN encoder for mask-only input (1 channel: M).
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(
                256,
                512,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class GestureClassificationMasksOnlyROICropModel(nn.Module):
    """
    Mask-only gesture classifier operating on cropped hand ROIs.

    Args:
        num_classes: Number of gesture classes to predict (default: 10).
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.backbone = MaskOnlyEncoder()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, 1, H, W) with channel M
               already cropped around the hand region.

        Returns:
            Logits of shape (B, num_classes).
        """
        feats = self.backbone(x)  # (B,512,h',w')
        pooled = self.pool(feats).view(x.size(0), -1)  # (B,512)
        logits = self.classifier(pooled)  # (B,num_classes)
        return logits

