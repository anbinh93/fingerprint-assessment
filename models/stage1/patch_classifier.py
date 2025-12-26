"""Patch quality classifier using lightweight CNN."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class SimpleCNN(nn.Module):
    """Simple CNN for patch quality classification when timm is not available."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        base_channels: int = 32
    ):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 4, base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(base_channels * 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class PatchQualityClassifier(nn.Module):
    """
    Patch-based quality classifier for fingerprint images.

    Classifies each patch into one of three quality categories:
    - Good (0): Clear ridge structure, high quality
    - Bad (1): Degraded quality, partial ridge visibility
    - Ugly (2): Very poor quality, no clear ridge structure

    Uses lightweight CNN backbones (MobileNetV3, EfficientNet) for efficiency.
    """

    QUALITY_LABELS = {0: 'good', 1: 'bad', 2: 'ugly'}

    def __init__(
        self,
        backbone: str = 'mobilenetv3_small_100',
        num_classes: int = 3,
        pretrained: bool = True,
        in_channels: int = 1,
        dropout: float = 0.2
    ):
        """
        Initialize patch quality classifier.

        Args:
            backbone: Backbone architecture name (from timm)
            num_classes: Number of quality classes
            pretrained: Whether to use pretrained weights
            in_channels: Number of input channels
            dropout: Dropout rate for classifier head
        """
        super().__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels

        if TIMM_AVAILABLE:
            # Create backbone from timm
            self.backbone = timm.create_model(
                backbone,
                pretrained=pretrained,
                num_classes=0,  # Remove classifier head
                in_chans=in_channels,
                drop_rate=dropout
            )
            # Get feature dimension
            self.feature_dim = self.backbone.num_features

            # Create classifier head
            self.classifier = nn.Sequential(
                nn.Linear(self.feature_dim, self.feature_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim // 2, num_classes)
            )
        else:
            # Use simple CNN fallback
            self.backbone = SimpleCNN(in_channels, num_classes)
            self.classifier = None  # Integrated in SimpleCNN

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input patch tensor (B, C, H, W)

        Returns:
            Class logits (B, num_classes)
        """
        if self.classifier is not None:
            features = self.backbone(x)
            return self.classifier(features)
        else:
            return self.backbone(x)

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict class labels and probabilities.

        Args:
            x: Input patch tensor

        Returns:
            Tuple of (predicted labels, probabilities)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            labels = torch.argmax(probs, dim=1)
            return labels, probs

    def get_quality_scores(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get quality scores (P_good) for each patch.

        Higher score = better quality.

        Args:
            x: Input patch tensor

        Returns:
            Quality scores (B,)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            return probs[:, 0]  # P(good)

    def get_detailed_scores(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get detailed quality scores for all classes.

        Args:
            x: Input patch tensor

        Returns:
            Dictionary with probabilities for each class
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            return {
                'good': probs[:, 0],
                'bad': probs[:, 1],
                'ugly': probs[:, 2]
            }


class EnsemblePatchClassifier(nn.Module):
    """Ensemble of multiple patch classifiers for improved robustness."""

    def __init__(
        self,
        backbones: list = ['mobilenetv3_small_100', 'efficientnet_b0'],
        num_classes: int = 3,
        in_channels: int = 1
    ):
        super().__init__()

        self.classifiers = nn.ModuleList([
            PatchQualityClassifier(
                backbone=bb,
                num_classes=num_classes,
                in_channels=in_channels
            ) for bb in backbones
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Average predictions from all classifiers."""
        logits = [clf(x) for clf in self.classifiers]
        return torch.stack(logits).mean(dim=0)


class MultiScalePatchClassifier(nn.Module):
    """
    Multi-scale patch classifier that processes patches at multiple resolutions.

    Useful for capturing both local details and broader context.
    """

    def __init__(
        self,
        backbone: str = 'mobilenetv3_small_100',
        num_classes: int = 3,
        in_channels: int = 1,
        scales: list = [1.0, 0.75, 0.5]
    ):
        super().__init__()

        self.scales = scales
        self.backbone = PatchQualityClassifier(
            backbone=backbone,
            num_classes=num_classes,
            in_channels=in_channels
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(num_classes * len(scales), num_classes * 2),
            nn.ReLU(inplace=True),
            nn.Linear(num_classes * 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with multi-scale processing.

        Args:
            x: Input patch tensor (B, C, H, W)

        Returns:
            Class logits (B, num_classes)
        """
        multi_scale_logits = []

        _, _, h, w = x.shape
        for scale in self.scales:
            if scale != 1.0:
                scaled = F.interpolate(
                    x,
                    size=(int(h * scale), int(w * scale)),
                    mode='bilinear',
                    align_corners=True
                )
                # Resize back to original
                scaled = F.interpolate(scaled, size=(h, w), mode='bilinear', align_corners=True)
            else:
                scaled = x

            logits = self.backbone(scaled)
            multi_scale_logits.append(logits)

        # Concatenate and fuse
        combined = torch.cat(multi_scale_logits, dim=1)
        return self.fusion(combined)
