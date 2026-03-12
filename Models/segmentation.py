import torch
import torch.nn as nn
import torch.nn.functional as F


class RGBDEncoder(nn.Module):
    """
    Lightweight encoder backbone for RGB-D input (4 channels).
    Progressive feature extractor: Conv2d(in_channels=4) -> BN -> ReLU -> MaxPool,
    with increasing feature dimensions.
    """

    def __init__(self):
        super(RGBDEncoder, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Optional extra block for further downscaling:
        self.extra_block = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.extra_block(x)
        return x


class HandAnalysisSegmenterModel(nn.Module):
    """
    Segmentation-only model for hand analysis.
    Predicts a pixel-wise hand mask from RGB-D input.
    """

    def __init__(self):
        super(HandAnalysisSegmenterModel, self).__init__()
        self.backbone = RGBDEncoder()
        backbone_out_channels = 512

        # Decoder for upsampling to original resolution
        self.seg_decoder = nn.Sequential(
            nn.ConvTranspose2d(
                backbone_out_channels, 256, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                256, 128, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                128, 64, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                64, 32, kernel_size=4, stride=2, padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.seg_head = nn.Conv2d(
            32, 1, kernel_size=1
        )  # Binary mask logits

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 4, height, width) for RGB-D

        Returns:
            Segmentation mask probabilities (batch_size, 1, height, width) in [0, 1]
        """
        features = self.backbone(
            x
        )  # Shape: (batch_size, 512, h/32, w/32) for input size 480x640
        seg_output = self.seg_decoder(features)
        mask = torch.sigmoid(
            self.seg_head(seg_output)
        )  # probabilities in [0, 1]
        return mask

