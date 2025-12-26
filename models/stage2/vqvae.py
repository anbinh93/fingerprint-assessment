"""VQ-VAE model for fingerprint tokenization."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .codebook import VectorQuantizer, VectorQuantizerEMA


class ResidualBlock(nn.Module):
    """Residual block for VQ-VAE encoder/decoder."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.skip = nn.Identity() if in_channels == out_channels else \
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.block(x)


class VQVAEEncoder(nn.Module):
    """
    VQ-VAE Encoder for fingerprint images.

    Downsamples the input image and produces latent representations.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 128,
        embedding_dim: int = 256,
        num_residual_layers: int = 2,
        downsample_factor: int = 8
    ):
        """
        Initialize encoder.

        Args:
            in_channels: Number of input channels
            hidden_channels: Hidden layer channels
            embedding_dim: Output embedding dimension
            num_residual_layers: Number of residual blocks
            downsample_factor: Total downsampling factor (2^n)
        """
        super().__init__()

        self.downsample_factor = downsample_factor
        num_downsample = {8: 3, 4: 2, 16: 4}[downsample_factor]

        layers = []

        # Initial conv
        layers.append(nn.Conv2d(in_channels, hidden_channels // 2, 4, stride=2, padding=1))
        layers.append(nn.BatchNorm2d(hidden_channels // 2))
        layers.append(nn.ReLU(inplace=True))

        # Downsampling blocks
        current_channels = hidden_channels // 2
        for i in range(num_downsample - 1):
            out_channels = min(hidden_channels * (2 ** i), hidden_channels * 4)
            layers.append(nn.Conv2d(current_channels, out_channels, 4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            current_channels = out_channels

        # Residual blocks
        for _ in range(num_residual_layers):
            layers.append(ResidualBlock(current_channels, current_channels))

        # Final projection to embedding dim
        layers.append(nn.Conv2d(current_channels, embedding_dim, kernel_size=1))

        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input image to latent representation.

        Args:
            x: Input image (B, C, H, W)

        Returns:
            Latent representation (B, embedding_dim, H/factor, W/factor)
        """
        return self.encoder(x)


class VQVAEDecoder(nn.Module):
    """
    VQ-VAE Decoder for fingerprint reconstruction.

    Upsamples latent representations back to image space.
    """

    def __init__(
        self,
        out_channels: int = 1,
        hidden_channels: int = 128,
        embedding_dim: int = 256,
        num_residual_layers: int = 2,
        upsample_factor: int = 8
    ):
        """
        Initialize decoder.

        Args:
            out_channels: Number of output channels
            hidden_channels: Hidden layer channels
            embedding_dim: Input embedding dimension
            num_residual_layers: Number of residual blocks
            upsample_factor: Total upsampling factor
        """
        super().__init__()

        self.upsample_factor = upsample_factor
        num_upsample = {8: 3, 4: 2, 16: 4}[upsample_factor]

        layers = []

        # Initial projection from embedding
        layers.append(nn.Conv2d(embedding_dim, hidden_channels * 4, kernel_size=3, padding=1))
        layers.append(nn.BatchNorm2d(hidden_channels * 4))
        layers.append(nn.ReLU(inplace=True))

        # Residual blocks
        for _ in range(num_residual_layers):
            layers.append(ResidualBlock(hidden_channels * 4, hidden_channels * 4))

        # Upsampling blocks
        current_channels = hidden_channels * 4
        for i in range(num_upsample - 1):
            out_ch = max(hidden_channels // (2 ** i), hidden_channels // 2)
            layers.append(nn.ConvTranspose2d(current_channels, out_ch, 4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            current_channels = out_ch

        # Final upsampling and output
        layers.append(nn.ConvTranspose2d(current_channels, out_channels, 4, stride=2, padding=1))
        layers.append(nn.Sigmoid())  # Output in [0, 1]

        self.decoder = nn.Sequential(*layers)

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation to image.

        Args:
            z_q: Quantized latent (B, embedding_dim, H, W)

        Returns:
            Reconstructed image (B, C, H*factor, W*factor)
        """
        return self.decoder(z_q)


class FingerprintVQVAE(nn.Module):
    """
    Complete VQ-VAE model for fingerprint tokenization and reconstruction.

    Converts fingerprint images to discrete token representations
    for use with the transformer restoration model.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 128,
        embedding_dim: int = 256,
        num_embeddings: int = 512,
        num_residual_layers: int = 2,
        downsample_factor: int = 8,
        commitment_cost: float = 0.25,
        use_ema: bool = True,
        ema_decay: float = 0.99
    ):
        """
        Initialize VQ-VAE.

        Args:
            in_channels: Number of input image channels
            hidden_channels: Hidden layer channels
            embedding_dim: Dimension of codebook embeddings
            num_embeddings: Number of codebook entries (vocabulary size)
            num_residual_layers: Number of residual blocks in encoder/decoder
            downsample_factor: Spatial downsampling factor
            commitment_cost: Weight for commitment loss
            use_ema: Whether to use EMA updates for codebook
            ema_decay: EMA decay rate (if use_ema=True)
        """
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.downsample_factor = downsample_factor

        # Encoder
        self.encoder = VQVAEEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim,
            num_residual_layers=num_residual_layers,
            downsample_factor=downsample_factor
        )

        # Vector Quantizer
        if use_ema:
            self.quantizer = VectorQuantizerEMA(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                commitment_cost=commitment_cost,
                decay=ema_decay
            )
        else:
            self.quantizer = VectorQuantizer(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                commitment_cost=commitment_cost
            )

        # Decoder
        self.decoder = VQVAEDecoder(
            out_channels=in_channels,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim,
            num_residual_layers=num_residual_layers,
            upsample_factor=downsample_factor
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image to continuous latent.

        Args:
            x: Input image (B, C, H, W)

        Returns:
            Latent representation (B, D, h, w)
        """
        return self.encoder(x)

    def quantize(
        self,
        z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize continuous latent to discrete tokens.

        Args:
            z: Continuous latent (B, D, h, w)

        Returns:
            Tuple of (quantized, vq_loss, token_indices)
        """
        return self.quantizer(z)

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Decode quantized latent to image.

        Args:
            z_q: Quantized latent (B, D, h, w)

        Returns:
            Reconstructed image (B, C, H, W)
        """
        return self.decoder(z_q)

    def forward(
        self,
        x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass: encode -> quantize -> decode.

        Args:
            x: Input image (B, C, H, W)

        Returns:
            Dictionary with:
                - reconstruction: Reconstructed image
                - vq_loss: Vector quantization loss
                - tokens: Token indices (B, h, w)
                - z_e: Pre-quantization latent
                - z_q: Post-quantization latent
        """
        # Encode
        z_e = self.encode(x)

        # Quantize
        z_q, vq_loss, tokens = self.quantize(z_e)

        # Decode
        reconstruction = self.decode(z_q)

        return {
            'reconstruction': reconstruction,
            'vq_loss': vq_loss,
            'tokens': tokens,
            'z_e': z_e,
            'z_q': z_q
        }

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert image to token indices.

        Args:
            x: Input image (B, C, H, W)

        Returns:
            Token indices (B, h, w)
        """
        with torch.no_grad():
            z_e = self.encode(x)
            _, _, tokens = self.quantize(z_e)
        return tokens

    def detokenize(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Convert token indices back to image.

        Args:
            tokens: Token indices (B, h, w)

        Returns:
            Reconstructed image (B, C, H, W)
        """
        with torch.no_grad():
            z_q = self.quantizer.get_codebook_entry(tokens)
            return self.decode(z_q)

    def get_token_grid_size(self, image_size: int) -> int:
        """
        Get the token grid size for a given image size.

        Args:
            image_size: Input image size (assumes square)

        Returns:
            Token grid size (assumes square)
        """
        return image_size // self.downsample_factor

    def get_codebook(self) -> torch.Tensor:
        """Get the codebook embeddings."""
        if hasattr(self.quantizer, 'embedding'):
            if isinstance(self.quantizer.embedding, nn.Embedding):
                return self.quantizer.embedding.weight
            return self.quantizer.embedding
        return None


class HierarchicalVQVAE(nn.Module):
    """
    Hierarchical VQ-VAE with multiple codebook levels.

    Captures both coarse and fine details for better reconstruction.
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 128,
        embedding_dim: int = 256,
        num_embeddings: List[int] = [512, 512],
        downsample_factors: List[int] = [8, 4]
    ):
        super().__init__()

        self.num_levels = len(num_embeddings)

        # Bottom level (coarsest)
        self.bottom_encoder = VQVAEEncoder(
            in_channels, hidden_channels, embedding_dim,
            downsample_factor=downsample_factors[0]
        )
        self.bottom_quantizer = VectorQuantizerEMA(num_embeddings[0], embedding_dim)
        self.bottom_decoder = VQVAEDecoder(
            in_channels, hidden_channels, embedding_dim,
            upsample_factor=downsample_factors[0]
        )

        # Top level (finer)
        if self.num_levels > 1:
            self.top_encoder = VQVAEEncoder(
                in_channels + embedding_dim, hidden_channels, embedding_dim,
                downsample_factor=downsample_factors[1]
            )
            self.top_quantizer = VectorQuantizerEMA(num_embeddings[1], embedding_dim)
            self.top_decoder = VQVAEDecoder(
                in_channels, hidden_channels, embedding_dim,
                upsample_factor=downsample_factors[1]
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Hierarchical encoding and decoding."""
        results = {}

        # Bottom level
        z_b = self.bottom_encoder(x)
        z_q_b, vq_loss_b, tokens_b = self.bottom_quantizer(z_b)
        dec_b = self.bottom_decoder(z_q_b)

        results['bottom_tokens'] = tokens_b
        results['bottom_vq_loss'] = vq_loss_b

        if self.num_levels > 1:
            # Upsample bottom quantized for conditioning
            z_q_b_up = F.interpolate(z_q_b, size=x.shape[2:], mode='bilinear', align_corners=True)

            # Top level with conditioning
            x_cond = torch.cat([x, z_q_b_up], dim=1)
            z_t = self.top_encoder(x_cond)
            z_q_t, vq_loss_t, tokens_t = self.top_quantizer(z_t)
            dec_t = self.top_decoder(z_q_t)

            results['top_tokens'] = tokens_t
            results['top_vq_loss'] = vq_loss_t
            results['reconstruction'] = dec_t + dec_b  # Residual
            results['vq_loss'] = vq_loss_b + vq_loss_t
        else:
            results['reconstruction'] = dec_b
            results['vq_loss'] = vq_loss_b

        return results
