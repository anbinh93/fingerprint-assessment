"""Masked Transformer for fingerprint token prediction."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PositionalEncoding2D(nn.Module):
    """2D sinusoidal positional encoding for image tokens."""

    def __init__(self, d_model: int, max_h: int = 64, max_w: int = 64):
        """
        Initialize 2D positional encoding.

        Args:
            d_model: Embedding dimension
            max_h: Maximum height
            max_w: Maximum width
        """
        super().__init__()

        self.d_model = d_model

        # Create positional encodings
        pe = torch.zeros(max_h, max_w, d_model)

        # Y positions
        y_position = torch.arange(0, max_h).unsqueeze(1).unsqueeze(2)
        # X positions
        x_position = torch.arange(0, max_w).unsqueeze(0).unsqueeze(2)

        # Dimension indices
        div_term = torch.exp(
            torch.arange(0, d_model // 2, 2).float() * (-math.log(10000.0) / (d_model // 2))
        )

        # Apply sinusoidal encoding
        pe[:, :, 0::4] = torch.sin(y_position * div_term)
        pe[:, :, 1::4] = torch.cos(y_position * div_term)
        pe[:, :, 2::4] = torch.sin(x_position * div_term)
        pe[:, :, 3::4] = torch.cos(x_position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor (B, N, D)
            h: Height of token grid
            w: Width of token grid

        Returns:
            Tensor with positional encoding added
        """
        pe = self.pe[:h, :w, :].view(h * w, self.d_model)
        return x + pe.unsqueeze(0)


class LearnablePositionalEncoding2D(nn.Module):
    """Learnable 2D positional encoding."""

    def __init__(self, d_model: int, max_h: int = 64, max_w: int = 64):
        super().__init__()
        self.row_embed = nn.Embedding(max_h, d_model // 2)
        self.col_embed = nn.Embedding(max_w, d_model // 2)
        self.max_h = max_h
        self.max_w = max_w

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Add learnable positional encoding."""
        row_indices = torch.arange(h, device=x.device)
        col_indices = torch.arange(w, device=x.device)

        row_emb = self.row_embed(row_indices).unsqueeze(1).expand(-1, w, -1)
        col_emb = self.col_embed(col_indices).unsqueeze(0).expand(h, -1, -1)

        pe = torch.cat([row_emb, col_emb], dim=-1).view(h * w, -1)
        return x + pe.unsqueeze(0)


class TransformerBlock(nn.Module):
    """Standard transformer block with pre-norm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(d_model)
        mlp_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention with pre-norm
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = x + attn_out

        # MLP with pre-norm
        x = x + self.mlp(self.norm2(x))

        return x


class MaskedFingerprintTransformer(nn.Module):
    """
    Bidirectional transformer for masked fingerprint token prediction.

    Takes a sequence of tokens with some masked positions and predicts
    the original tokens at the masked positions.
    """

    MASK_TOKEN_ID = -1  # Special ID for mask token

    def __init__(
        self,
        vocab_size: int = 512,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        max_seq_len: int = 1024
    ):
        """
        Initialize masked transformer.

        Args:
            vocab_size: Size of token vocabulary (codebook size)
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            mlp_ratio: MLP expansion ratio
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # Token embedding (vocab_size + 1 for [MASK] token)
        self.token_embedding = nn.Embedding(vocab_size + 1, embed_dim)
        self.mask_token_id = vocab_size  # Use last index for mask

        # Positional encoding
        self.pos_encoding = LearnablePositionalEncoding2D(
            embed_dim,
            max_h=int(math.sqrt(max_seq_len)),
            max_w=int(math.sqrt(max_seq_len))
        )

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

        # Output head
        self.norm = nn.LayerNorm(embed_dim)
        self.output_head = nn.Linear(embed_dim, vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for masked token prediction.

        Args:
            tokens: Input tokens (B, H, W) - original tokens
            mask: Boolean mask (B, H, W) - True where tokens are masked

        Returns:
            Logits for each position (B, H, W, vocab_size)
        """
        B, H, W = tokens.shape

        # Replace masked positions with mask token
        masked_tokens = tokens.clone()
        masked_tokens[mask] = self.mask_token_id

        # Flatten to sequence: (B, H, W) -> (B, H*W)
        masked_tokens = masked_tokens.view(B, -1)

        # Embed tokens: (B, N) -> (B, N, D)
        x = self.token_embedding(masked_tokens)

        # Add positional encoding
        x = self.pos_encoding(x, H, W)

        # Transformer layers
        for layer in self.layers:
            x = layer(x)

        # Output projection
        x = self.norm(x)
        logits = self.output_head(x)

        # Reshape back: (B, N, V) -> (B, H, W, V)
        logits = logits.view(B, H, W, self.vocab_size)

        return logits

    def predict(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Predict tokens at masked positions.

        Args:
            tokens: Input tokens with some positions masked
            mask: Boolean mask indicating masked positions
            temperature: Sampling temperature

        Returns:
            Predicted tokens (B, H, W)
        """
        with torch.no_grad():
            logits = self.forward(tokens, mask)

            # Apply temperature
            logits = logits / temperature

            # Sample or argmax
            if temperature > 0:
                probs = F.softmax(logits, dim=-1)
                # Flatten for sampling
                B, H, W, V = probs.shape
                probs_flat = probs.view(-1, V)
                predicted_flat = torch.multinomial(probs_flat, num_samples=1).squeeze(-1)
                predicted = predicted_flat.view(B, H, W)
            else:
                predicted = torch.argmax(logits, dim=-1)

        # Only replace masked positions
        output = tokens.clone()
        output[mask] = predicted[mask]

        return output

    def iterative_predict(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        num_iterations: int = 10,
        temperature_schedule: str = 'linear'
    ) -> torch.Tensor:
        """
        Iteratively predict tokens using masked autoregressive approach.

        Progressively unmasks tokens based on confidence.

        Args:
            tokens: Input tokens
            mask: Initial mask
            num_iterations: Number of refinement iterations
            temperature_schedule: 'linear', 'cosine', or 'constant'

        Returns:
            Final predicted tokens
        """
        current_tokens = tokens.clone()
        current_mask = mask.clone()

        num_masked = current_mask.sum().item()
        unmask_per_iter = max(1, num_masked // num_iterations)

        for i in range(num_iterations):
            if not current_mask.any():
                break

            # Get temperature for this iteration
            progress = i / num_iterations
            if temperature_schedule == 'linear':
                temperature = 1.0 - 0.9 * progress
            elif temperature_schedule == 'cosine':
                temperature = 0.5 * (1 + math.cos(math.pi * progress))
            else:
                temperature = 1.0

            # Get predictions
            with torch.no_grad():
                logits = self.forward(current_tokens, current_mask)
                probs = F.softmax(logits / temperature, dim=-1)

            # Get confidence (max probability)
            confidence, predicted = probs.max(dim=-1)

            # Find most confident masked positions to unmask
            masked_confidence = confidence.clone()
            masked_confidence[~current_mask] = -float('inf')

            # Flatten for top-k selection
            B = tokens.shape[0]
            flat_conf = masked_confidence.view(B, -1)
            flat_mask = current_mask.view(B, -1)

            for b in range(B):
                num_to_unmask = min(unmask_per_iter, flat_mask[b].sum().item())
                if num_to_unmask > 0:
                    topk_indices = torch.topk(flat_conf[b], int(num_to_unmask)).indices
                    flat_mask[b, topk_indices] = False

            current_mask = flat_mask.view_as(mask)
            current_tokens[~current_mask & mask] = predicted[~current_mask & mask]

        # Final prediction for any remaining masked tokens
        if current_mask.any():
            current_tokens = self.predict(current_tokens, current_mask, temperature=0.1)

        return current_tokens


class ConditionalTransformer(MaskedFingerprintTransformer):
    """
    Transformer with additional conditioning (e.g., quality scores).
    """

    def __init__(
        self,
        vocab_size: int = 512,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        condition_dim: int = 64,
        **kwargs
    ):
        super().__init__(vocab_size, embed_dim, num_heads, num_layers, **kwargs)

        # Condition projection
        self.condition_proj = nn.Sequential(
            nn.Linear(condition_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with optional conditioning.

        Args:
            tokens: Input tokens (B, H, W)
            mask: Boolean mask (B, H, W)
            condition: Optional condition tensor (B, H, W, condition_dim)

        Returns:
            Logits (B, H, W, vocab_size)
        """
        B, H, W = tokens.shape

        # Replace masked positions
        masked_tokens = tokens.clone()
        masked_tokens[mask] = self.mask_token_id
        masked_tokens = masked_tokens.view(B, -1)

        # Embed
        x = self.token_embedding(masked_tokens)
        x = self.pos_encoding(x, H, W)

        # Add condition if provided
        if condition is not None:
            cond_flat = condition.view(B, H * W, -1)
            cond_emb = self.condition_proj(cond_flat)
            x = x + cond_emb

        # Transformer
        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.output_head(x)

        return logits.view(B, H, W, self.vocab_size)
