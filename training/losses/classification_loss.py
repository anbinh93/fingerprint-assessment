"""Loss functions for patch quality classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class WeightedCrossEntropyLoss(nn.Module):
    """Cross-entropy loss with class weights."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        """
        Initialize weighted cross-entropy loss.

        Args:
            class_weights: Per-class weights [w_good, w_bad, w_ugly]
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute weighted cross-entropy loss.

        Args:
            pred: Predicted logits (B, num_classes)
            target: Ground truth labels (B,)

        Returns:
            Loss value
        """
        if self.class_weights is not None:
            weight = self.class_weights.to(pred.device)
        else:
            weight = None

        return F.cross_entropy(
            pred, target,
            weight=weight,
            label_smoothing=self.label_smoothing
        )


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    Focuses training on hard examples by down-weighting easy examples.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None
    ):
        """
        Initialize focal loss.

        Args:
            alpha: Balancing factor
            gamma: Focusing parameter (higher = more focus on hard examples)
            class_weights: Per-class weights
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            pred: Predicted logits (B, num_classes)
            target: Ground truth labels (B,)

        Returns:
            Loss value
        """
        # Compute cross entropy
        ce_loss = F.cross_entropy(
            pred, target,
            weight=self.class_weights.to(pred.device) if self.class_weights is not None else None,
            reduction='none'
        )

        # Compute focal weight
        pt = torch.exp(-ce_loss)
        focal_weight = self.alpha * (1 - pt) ** self.gamma

        return (focal_weight * ce_loss).mean()


class QualityAwareLoss(nn.Module):
    """
    Quality-aware classification loss.

    Gives higher weight to patches near decision boundaries.
    """

    def __init__(
        self,
        base_loss: nn.Module = None,
        boundary_weight: float = 2.0
    ):
        super().__init__()
        self.base_loss = base_loss or WeightedCrossEntropyLoss()
        self.boundary_weight = boundary_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        quality_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute quality-aware loss.

        Args:
            pred: Predicted logits (B, num_classes)
            target: Ground truth labels (B,)
            quality_scores: Optional quality scores for each sample

        Returns:
            Loss value
        """
        # Base loss per sample
        base_loss = F.cross_entropy(pred, target, reduction='none')

        if quality_scores is not None:
            # Higher weight for samples near quality boundaries
            # Quality around 0.5 gets higher weight
            boundary_factor = 1 - 2 * torch.abs(quality_scores - 0.5)
            weights = 1.0 + self.boundary_weight * boundary_factor
            loss = (base_loss * weights).mean()
        else:
            loss = base_loss.mean()

        return loss
