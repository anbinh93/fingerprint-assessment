"""Loss functions for VQ-VAE training."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class VQVAELoss(nn.Module):
    """
    Combined loss for VQ-VAE training.

    Components:
    - Reconstruction loss (L1/L2)
    - VQ loss (commitment + codebook)
    - Optional perceptual loss
    """

    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        vq_weight: float = 1.0,
        perceptual_weight: float = 0.0,
        reconstruction_type: str = 'l1'
    ):
        """
        Initialize VQ-VAE loss.

        Args:
            reconstruction_weight: Weight for reconstruction loss
            vq_weight: Weight for VQ loss
            perceptual_weight: Weight for perceptual loss
            reconstruction_type: 'l1', 'l2', or 'mixed'
        """
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
        self.vq_weight = vq_weight
        self.perceptual_weight = perceptual_weight
        self.reconstruction_type = reconstruction_type

        if perceptual_weight > 0:
            self.perceptual_loss = PerceptualLoss()
        else:
            self.perceptual_loss = None

    def forward(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        vq_loss: torch.Tensor
    ) -> dict:
        """
        Compute VQ-VAE loss.

        Args:
            reconstruction: Reconstructed image (B, C, H, W)
            target: Original image (B, C, H, W)
            vq_loss: Vector quantization loss from codebook

        Returns:
            Dictionary with total loss and components
        """
        # Reconstruction loss
        if self.reconstruction_type == 'l1':
            recon_loss = F.l1_loss(reconstruction, target)
        elif self.reconstruction_type == 'l2':
            recon_loss = F.mse_loss(reconstruction, target)
        else:  # mixed
            recon_loss = 0.5 * F.l1_loss(reconstruction, target) + \
                        0.5 * F.mse_loss(reconstruction, target)

        # Perceptual loss
        if self.perceptual_loss is not None:
            percep_loss = self.perceptual_loss(reconstruction, target)
        else:
            percep_loss = torch.tensor(0.0, device=reconstruction.device)

        # Total loss
        total_loss = (
            self.reconstruction_weight * recon_loss +
            self.vq_weight * vq_loss +
            self.perceptual_weight * percep_loss
        )

        return {
            'total': total_loss,
            'reconstruction': recon_loss,
            'vq': vq_loss,
            'perceptual': percep_loss
        }


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG features.

    Compares high-level features between reconstruction and target.
    """

    def __init__(
        self,
        layers: list = [3, 8, 15],
        normalize: bool = True
    ):
        """
        Initialize perceptual loss.

        Args:
            layers: VGG layer indices to extract features from
            normalize: Whether to normalize features
        """
        super().__init__()
        self.layers = layers
        self.normalize = normalize

        # Load VGG (lazy initialization)
        self.vgg = None

    def _init_vgg(self, device):
        """Lazily initialize VGG."""
        if self.vgg is not None:
            return

        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        except ImportError:
            from torchvision.models import vgg16
            vgg = vgg16(pretrained=True).features

        # Extract layers
        self.vgg = nn.ModuleList()
        prev_idx = 0
        for idx in sorted(self.layers):
            self.vgg.append(nn.Sequential(*list(vgg.children())[prev_idx:idx]))
            prev_idx = idx

        for param in self.vgg.parameters():
            param.requires_grad = False

        self.vgg = self.vgg.to(device)
        self.vgg.eval()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute perceptual loss.

        Args:
            pred: Predicted image (B, C, H, W)
            target: Target image (B, C, H, W)

        Returns:
            Perceptual loss value
        """
        self._init_vgg(pred.device)

        # Convert grayscale to RGB if needed
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        loss = 0.0

        x_pred = pred
        x_target = target

        for layer in self.vgg:
            x_pred = layer(x_pred)
            x_target = layer(x_target)

            if self.normalize:
                # Normalize features
                x_pred_norm = x_pred / (x_pred.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)
                x_target_norm = x_target / (x_target.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)
                loss += F.mse_loss(x_pred_norm, x_target_norm)
            else:
                loss += F.mse_loss(x_pred, x_target)

        return loss / len(self.vgg)


class SSIMLoss(nn.Module):
    """
    SSIM-based loss for improved perceptual quality.

    Structural Similarity Index combines luminance, contrast, and structure.
    """

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        size_average: bool = True
    ):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.size_average = size_average

        # Create Gaussian window
        self.register_buffer('window', self._create_window(window_size, sigma))

    def _create_window(self, window_size: int, sigma: float) -> torch.Tensor:
        """Create Gaussian window for SSIM."""
        coords = torch.arange(window_size).float()
        coords -= window_size // 2

        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()

        window = g.unsqueeze(0) * g.unsqueeze(1)
        window = window.unsqueeze(0).unsqueeze(0)

        return window

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute SSIM loss.

        Args:
            pred: Predicted image (B, C, H, W)
            target: Target image (B, C, H, W)

        Returns:
            1 - SSIM (loss form)
        """
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        channels = pred.shape[1]
        window = self.window.repeat(channels, 1, 1, 1).to(pred.device)

        mu1 = F.conv2d(pred, window, padding=self.window_size // 2, groups=channels)
        mu2 = F.conv2d(target, window, padding=self.window_size // 2, groups=channels)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, window, padding=self.window_size // 2, groups=channels) - mu1_sq
        sigma2_sq = F.conv2d(target * target, window, padding=self.window_size // 2, groups=channels) - mu2_sq
        sigma12 = F.conv2d(pred * target, window, padding=self.window_size // 2, groups=channels) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if self.size_average:
            return 1 - ssim_map.mean()
        else:
            return 1 - ssim_map.mean(dim=[1, 2, 3])
