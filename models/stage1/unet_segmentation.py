"""U-Net model for fingerprint ROI segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ConvBlock(nn.Module):
    """Double convolution block for U-Net."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNetEncoder(nn.Module):
    """Encoder part of U-Net."""

    def __init__(
        self,
        in_channels: int = 1,
        features: List[int] = [64, 128, 256, 512],
        dropout: float = 0.0
    ):
        super().__init__()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder blocks
        for feature in features:
            self.downs.append(ConvBlock(in_channels, feature, dropout))
            in_channels = feature

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through encoder.

        Returns:
            Tuple of (bottleneck features, list of skip connections)
        """
        skip_connections = []

        for down in self.downs[:-1]:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Last encoder block without pooling (bottleneck)
        x = self.downs[-1](x)

        return x, skip_connections


class UNetDecoder(nn.Module):
    """Decoder part of U-Net."""

    def __init__(
        self,
        features: List[int] = [512, 256, 128, 64],
        dropout: float = 0.0
    ):
        super().__init__()
        self.ups = nn.ModuleList()

        # Decoder blocks
        for i in range(len(features) - 1):
            # Upsampling
            self.ups.append(
                nn.ConvTranspose2d(features[i], features[i + 1], kernel_size=2, stride=2)
            )
            # Conv block (input: concatenated features)
            self.ups.append(
                ConvBlock(features[i], features[i + 1], dropout)
            )

    def forward(
        self,
        x: torch.Tensor,
        skip_connections: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Forward pass through decoder.

        Args:
            x: Bottleneck features
            skip_connections: List of skip connections from encoder

        Returns:
            Decoded features
        """
        skip_connections = skip_connections[::-1]  # Reverse order

        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)  # Upsample

            skip = skip_connections[i // 2]

            # Handle size mismatch
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)

            x = torch.cat([skip, x], dim=1)  # Concatenate
            x = self.ups[i + 1](x)  # Conv block

        return x


class FingerprintUNet(nn.Module):
    """
    U-Net architecture for fingerprint ROI segmentation.

    Segments fingerprint foreground from background, producing a binary mask.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: List[int] = [64, 128, 256, 512],
        dropout: float = 0.1
    ):
        """
        Initialize U-Net.

        Args:
            in_channels: Number of input channels (1 for grayscale)
            out_channels: Number of output channels (1 for binary mask)
            features: List of feature channels for each encoder level
            dropout: Dropout rate
        """
        super().__init__()

        self.encoder = UNetEncoder(in_channels, features, dropout)
        self.decoder = UNetDecoder(features[::-1], dropout)

        # Final convolution
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input image tensor (B, 1, H, W)

        Returns:
            Segmentation mask logits (B, 1, H, W)
        """
        # Encoder
        bottleneck, skip_connections = self.encoder(x)

        # Decoder
        x = self.decoder(bottleneck, skip_connections)

        # Final output
        return self.final_conv(x)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict binary segmentation mask.

        Args:
            x: Input image tensor
            threshold: Threshold for binarization

        Returns:
            Binary mask (B, 1, H, W)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
            return (probs > threshold).float()

    def get_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Get encoder features (useful for transfer learning).

        Returns:
            Tuple of (bottleneck features, skip connections)
        """
        return self.encoder(x)


class AttentionGate(nn.Module):
    """Attention gate for focusing on relevant features."""

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        # Handle size mismatch
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(FingerprintUNet):
    """U-Net with attention gates for improved segmentation."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: List[int] = [64, 128, 256, 512],
        dropout: float = 0.1
    ):
        super().__init__(in_channels, out_channels, features, dropout)

        # Add attention gates
        self.attention_gates = nn.ModuleList()
        reversed_features = features[::-1]

        for i in range(len(reversed_features) - 1):
            self.attention_gates.append(
                AttentionGate(
                    F_g=reversed_features[i],
                    F_l=reversed_features[i + 1],
                    F_int=reversed_features[i + 1] // 2
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        bottleneck, skip_connections = self.encoder(x)
        skip_connections = skip_connections[::-1]

        # Decoder with attention
        x = bottleneck
        for i in range(0, len(self.decoder.ups), 2):
            x = self.decoder.ups[i](x)  # Upsample

            skip = skip_connections[i // 2]

            # Apply attention gate
            skip = self.attention_gates[i // 2](x, skip)

            # Handle size mismatch
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)

            x = torch.cat([skip, x], dim=1)
            x = self.decoder.ups[i + 1](x)

        return self.final_conv(x)
