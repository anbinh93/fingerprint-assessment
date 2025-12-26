"""Loss functions for masked transformer training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerLoss(nn.Module):
    """
    Loss function for masked fingerprint transformer.

    Computes cross-entropy only on masked positions.
    """

    def __init__(
        self,
        label_smoothing: float = 0.1,
        ignore_index: int = -100
    ):
        """
        Initialize transformer loss.

        Args:
            label_smoothing: Label smoothing factor
            ignore_index: Index to ignore in loss computation
        """
        super().__init__()
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor
    ) -> dict:
        """
        Compute loss on masked positions.

        Args:
            logits: Predicted logits (B, H, W, vocab_size)
            targets: Ground truth tokens (B, H, W)
            mask: Boolean mask (B, H, W) - True where tokens were masked

        Returns:
            Dictionary with loss and metrics
        """
        B, H, W, V = logits.shape

        # Flatten
        logits_flat = logits.view(-1, V)  # (B*H*W, V)
        targets_flat = targets.view(-1)    # (B*H*W,)
        mask_flat = mask.view(-1)          # (B*H*W,)

        # Only compute loss on masked positions
        masked_logits = logits_flat[mask_flat]
        masked_targets = targets_flat[mask_flat]

        if len(masked_targets) == 0:
            return {
                'total': torch.tensor(0.0, device=logits.device),
                'accuracy': torch.tensor(0.0, device=logits.device),
                'num_masked': 0
            }

        # Cross-entropy with label smoothing
        loss = F.cross_entropy(
            masked_logits,
            masked_targets,
            label_smoothing=self.label_smoothing
        )

        # Compute accuracy
        with torch.no_grad():
            predictions = torch.argmax(masked_logits, dim=-1)
            accuracy = (predictions == masked_targets).float().mean()

        return {
            'total': loss,
            'accuracy': accuracy,
            'num_masked': len(masked_targets)
        }


class ContrastiveMaskingLoss(nn.Module):
    """
    Contrastive loss for learning better token representations.

    Encourages similar tokens in similar contexts to have similar representations.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,
        tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute contrastive loss.

        Args:
            features: Token features (B, N, D)
            tokens: Token indices (B, N)

        Returns:
            Contrastive loss
        """
        B, N, D = features.shape

        # Normalize features
        features_norm = F.normalize(features, dim=-1)

        # Compute similarity matrix
        sim_matrix = torch.matmul(features_norm, features_norm.transpose(-1, -2))
        sim_matrix = sim_matrix / self.temperature

        # Create labels: same tokens should be similar
        tokens_expanded = tokens.unsqueeze(-1)  # (B, N, 1)
        labels = (tokens_expanded == tokens_expanded.transpose(-1, -2)).float()

        # Mask diagonal (self-similarity)
        eye = torch.eye(N, device=features.device).unsqueeze(0)
        labels = labels * (1 - eye)
        sim_matrix = sim_matrix - eye * 1e9

        # InfoNCE-style loss
        exp_sim = torch.exp(sim_matrix)
        log_prob = sim_matrix - torch.log(exp_sim.sum(dim=-1, keepdim=True))

        # Weighted by positive pairs
        loss = -(labels * log_prob).sum(dim=-1) / labels.sum(dim=-1).clamp(min=1)
        return loss.mean()


class DiversityLoss(nn.Module):
    """
    Diversity loss to encourage codebook usage.

    Penalizes when only a few codebook entries are used.
    """

    def __init__(self, num_codes: int):
        super().__init__()
        self.num_codes = num_codes

    def forward(self, token_indices: torch.Tensor) -> torch.Tensor:
        """
        Compute diversity loss.

        Args:
            token_indices: Token indices (B, H, W)

        Returns:
            Diversity loss (negative entropy)
        """
        # Count usage of each code
        flat_indices = token_indices.view(-1)

        # One-hot encode
        one_hot = F.one_hot(flat_indices, self.num_codes).float()

        # Average usage
        usage = one_hot.mean(dim=0)

        # Entropy (maximize = minimize negative entropy)
        entropy = -(usage * torch.log(usage + 1e-10)).sum()

        # Normalize by max entropy
        max_entropy = torch.log(torch.tensor(self.num_codes, dtype=torch.float32))

        return 1.0 - entropy / max_entropy
