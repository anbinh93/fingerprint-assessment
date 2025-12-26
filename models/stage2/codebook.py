"""Vector Quantization codebook implementations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class VectorQuantizer(nn.Module):
    """
    Vector Quantization layer using straight-through estimator.

    Quantizes continuous latent vectors to discrete codebook entries.
    """

    def __init__(
        self,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        commitment_cost: float = 0.25
    ):
        """
        Initialize Vector Quantizer.

        Args:
            num_embeddings: Number of codebook entries (K)
            embedding_dim: Dimension of each codebook entry (D)
            commitment_cost: Weight for commitment loss (beta)
        """
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        # Codebook
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)

    def forward(
        self,
        z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through quantizer.

        Args:
            z: Input latent tensor (B, D, H, W)

        Returns:
            Tuple of:
                - quantized: Quantized tensor (B, D, H, W)
                - vq_loss: Vector quantization loss
                - encoding_indices: Indices of selected codebook entries (B, H, W)
        """
        # Reshape z: (B, D, H, W) -> (B*H*W, D)
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, self.embedding_dim)

        # Calculate distances to codebook entries
        # ||z - e||^2 = ||z||^2 + ||e||^2 - 2*z*e
        d = torch.sum(z_flat ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1) - \
            2 * torch.matmul(z_flat, self.embedding.weight.t())

        # Find nearest codebook entry
        encoding_indices = torch.argmin(d, dim=1)

        # Quantize
        z_q = self.embedding(encoding_indices).view(z.shape)

        # Compute losses
        e_latent_loss = F.mse_loss(z_q.detach(), z)  # Commitment loss
        q_latent_loss = F.mse_loss(z_q, z.detach())  # Codebook loss

        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # Straight-through estimator
        z_q = z + (z_q - z).detach()

        # Reshape back: (B, H, W, D) -> (B, D, H, W)
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        # Reshape indices: (B*H*W,) -> (B, H, W)
        batch_size = z.shape[0]
        encoding_indices = encoding_indices.view(batch_size, z.shape[1], z.shape[2])

        return z_q, vq_loss, encoding_indices

    def get_codebook_entry(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Get codebook entries for given indices.

        Args:
            indices: Tensor of indices (B, H, W)

        Returns:
            Codebook entries (B, D, H, W)
        """
        # (B, H, W) -> (B, H, W, D) -> (B, D, H, W)
        z_q = self.embedding(indices)
        z_q = z_q.permute(0, 3, 1, 2).contiguous()
        return z_q


class VectorQuantizerEMA(nn.Module):
    """
    Vector Quantization with Exponential Moving Average (EMA) updates.

    More stable training compared to gradient-based updates.
    """

    def __init__(
        self,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        commitment_cost: float = 0.25,
        decay: float = 0.99,
        epsilon: float = 1e-5
    ):
        """
        Initialize Vector Quantizer with EMA.

        Args:
            num_embeddings: Number of codebook entries
            embedding_dim: Dimension of each entry
            commitment_cost: Weight for commitment loss
            decay: EMA decay rate
            epsilon: Small constant for numerical stability
        """
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        # Codebook
        embed = torch.randn(num_embeddings, embedding_dim)
        self.register_buffer('embedding', embed)
        self.register_buffer('cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('ema_w', embed.clone())

    def forward(
        self,
        z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with EMA updates during training.

        Args:
            z: Input latent tensor (B, D, H, W)

        Returns:
            Tuple of (quantized, vq_loss, encoding_indices)
        """
        # Reshape: (B, D, H, W) -> (B*H*W, D)
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, self.embedding_dim)

        # Calculate distances
        d = torch.sum(z_flat ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding ** 2, dim=1) - \
            2 * torch.matmul(z_flat, self.embedding.t())

        # Find nearest
        encoding_indices = torch.argmin(d, dim=1)
        encodings = F.one_hot(encoding_indices, self.num_embeddings).float()

        # Quantize
        z_q = torch.matmul(encodings, self.embedding).view(z.shape)

        # EMA update during training
        if self.training:
            # Update cluster sizes
            self.cluster_size.data.mul_(self.decay).add_(
                encodings.sum(0), alpha=1 - self.decay
            )

            # Update embeddings
            dw = torch.matmul(encodings.t(), z_flat)
            self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)

            # Normalize
            n = self.cluster_size.sum()
            cluster_size = (
                (self.cluster_size + self.epsilon)
                / (n + self.num_embeddings * self.epsilon) * n
            )
            self.embedding.data.copy_(self.ema_w / cluster_size.unsqueeze(1))

        # Commitment loss only (codebook is updated via EMA)
        e_latent_loss = F.mse_loss(z_q.detach(), z)
        vq_loss = self.commitment_cost * e_latent_loss

        # Straight-through
        z_q = z + (z_q - z).detach()

        # Reshape back
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        batch_size = z.shape[0]
        encoding_indices = encoding_indices.view(batch_size, z.shape[1], z.shape[2])

        return z_q, vq_loss, encoding_indices

    def get_codebook_entry(self, indices: torch.Tensor) -> torch.Tensor:
        """Get codebook entries for given indices."""
        flat_indices = indices.view(-1)
        z_q = self.embedding[flat_indices]
        z_q = z_q.view(indices.shape + (self.embedding_dim,))
        z_q = z_q.permute(0, 3, 1, 2).contiguous()
        return z_q

    def get_codebook_usage(self) -> torch.Tensor:
        """Get usage statistics for each codebook entry."""
        return self.cluster_size / self.cluster_size.sum()


class GumbelVectorQuantizer(nn.Module):
    """
    Vector Quantization using Gumbel-Softmax for differentiable sampling.

    Useful for end-to-end training scenarios.
    """

    def __init__(
        self,
        num_embeddings: int = 512,
        embedding_dim: int = 256,
        temperature: float = 1.0,
        straight_through: bool = True
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.straight_through = straight_through

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.projection = nn.Linear(embedding_dim, num_embeddings)

    def forward(
        self,
        z: torch.Tensor,
        temperature: float = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with Gumbel-Softmax.

        Args:
            z: Input tensor (B, D, H, W)
            temperature: Sampling temperature (uses self.temperature if None)

        Returns:
            Tuple of (quantized, entropy_loss, soft_indices)
        """
        temperature = temperature if temperature is not None else self.temperature

        # (B, D, H, W) -> (B, H, W, D)
        z = z.permute(0, 2, 3, 1).contiguous()
        shape = z.shape
        z_flat = z.view(-1, self.embedding_dim)

        # Project to logits
        logits = self.projection(z_flat)

        if self.training:
            # Gumbel-Softmax
            soft_one_hot = F.gumbel_softmax(logits, tau=temperature, hard=self.straight_through)
        else:
            # Hard selection during inference
            indices = torch.argmax(logits, dim=-1)
            soft_one_hot = F.one_hot(indices, self.num_embeddings).float()

        # Get quantized
        z_q = torch.matmul(soft_one_hot, self.embedding.weight)
        z_q = z_q.view(shape)

        # Entropy regularization
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean()

        # Reshape back
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        # Get indices
        encoding_indices = torch.argmax(soft_one_hot, dim=-1)
        encoding_indices = encoding_indices.view(shape[0], shape[1], shape[2])

        return z_q, -entropy, encoding_indices  # Negative entropy as loss (maximize entropy)

    def set_temperature(self, temperature: float):
        """Update sampling temperature."""
        self.temperature = temperature
