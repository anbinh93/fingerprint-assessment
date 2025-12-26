"""Quality and weight map generation for fingerprint images."""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union

from .patch_classifier import PatchQualityClassifier


class QualityWeightMapper:
    """
    Generate quality maps and weight maps from fingerprint images.

    Uses a patch classifier to assess local quality and applies
    fuzzy logic transformation to generate weights for matching.
    """

    def __init__(
        self,
        classifier: PatchQualityClassifier,
        patch_size: int = 32,
        stride: int = 16,
        alpha: float = 10.0,
        beta: float = 0.5,
        device: Optional[torch.device] = None
    ):
        """
        Initialize quality/weight mapper.

        Args:
            classifier: Trained patch quality classifier
            patch_size: Size of patches to extract
            stride: Stride for sliding window
            alpha: Sigmoid steepness for weight transformation
            beta: Sigmoid center point (quality threshold)
            device: Device to run inference on
        """
        self.classifier = classifier
        self.patch_size = patch_size
        self.stride = stride
        self.alpha = alpha
        self.beta = beta
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.classifier.to(self.device)
        self.classifier.eval()

    def compute_quality_map(
        self,
        image: Union[np.ndarray, torch.Tensor],
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> np.ndarray:
        """
        Compute pixel-wise quality map from image.

        Args:
            image: Input fingerprint image (H, W) or (B, 1, H, W)
            mask: Optional ROI mask

        Returns:
            Quality map (H, W) with values in [0, 1]
        """
        # Convert to tensor if needed
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
            if image.dim() == 2:
                image = image.unsqueeze(0).unsqueeze(0)  # Add batch and channel

        image = image.to(self.device)
        _, _, h, w = image.shape

        # Initialize quality map
        quality_map = torch.zeros(h, w, device=self.device)
        count_map = torch.zeros(h, w, device=self.device)

        # Extract and classify patches
        patches = []
        positions = []

        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                # Skip if outside mask
                if mask is not None:
                    if isinstance(mask, np.ndarray):
                        mask_patch = mask[y:y + self.patch_size, x:x + self.patch_size]
                    else:
                        mask_patch = mask[0, 0, y:y + self.patch_size, x:x + self.patch_size].cpu().numpy()
                    if mask_patch.mean() < 0.5:
                        continue

                patch = image[0, :, y:y + self.patch_size, x:x + self.patch_size]
                patches.append(patch)
                positions.append((y, x))

        if len(patches) == 0:
            return quality_map.cpu().numpy()

        # Batch inference
        patches_tensor = torch.stack(patches)
        with torch.no_grad():
            quality_scores = self.classifier.get_quality_scores(patches_tensor)

        # Fill quality map
        for score, (y, x) in zip(quality_scores, positions):
            quality_map[y:y + self.patch_size, x:x + self.patch_size] += score.item()
            count_map[y:y + self.patch_size, x:x + self.patch_size] += 1

        # Average overlapping regions
        count_map = torch.clamp(count_map, min=1)
        quality_map = quality_map / count_map

        return quality_map.cpu().numpy()

    def compute_weight_map(
        self,
        quality_map: np.ndarray,
        alpha: Optional[float] = None,
        beta: Optional[float] = None
    ) -> np.ndarray:
        """
        Transform quality map to weight map using sigmoid function.

        Applies fuzzy logic: W(x,y) = 1 / (1 + exp(-alpha * (Q(x,y) - beta)))

        Args:
            quality_map: Quality map (H, W)
            alpha: Sigmoid steepness (default: self.alpha)
            beta: Sigmoid center (default: self.beta)

        Returns:
            Weight map (H, W) with values in [0, 1]
        """
        alpha = alpha if alpha is not None else self.alpha
        beta = beta if beta is not None else self.beta

        # Sigmoid transformation
        weight_map = 1 / (1 + np.exp(-alpha * (quality_map - beta)))

        return weight_map

    def compute_maps(
        self,
        image: Union[np.ndarray, torch.Tensor],
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Compute both quality and weight maps.

        Args:
            image: Input fingerprint image
            mask: Optional ROI mask

        Returns:
            Dictionary with 'quality_map' and 'weight_map'
        """
        quality_map = self.compute_quality_map(image, mask)
        weight_map = self.compute_weight_map(quality_map)

        return {
            'quality_map': quality_map,
            'weight_map': weight_map
        }

    def get_inpainting_mask(
        self,
        quality_map: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Generate binary mask for regions needing restoration.

        Args:
            quality_map: Quality map (H, W)
            threshold: Quality threshold (below = needs restoration)

        Returns:
            Binary mask (H, W) - 1 where restoration needed
        """
        return (quality_map < threshold).astype(np.float32)

    def get_minutiae_weights(
        self,
        weight_map: np.ndarray,
        minutiae_positions: np.ndarray
    ) -> np.ndarray:
        """
        Get weights for minutiae based on their positions.

        Args:
            weight_map: Weight map (H, W)
            minutiae_positions: Array of (x, y) positions (N, 2)

        Returns:
            Array of weights (N,)
        """
        weights = []
        h, w = weight_map.shape

        for pos in minutiae_positions:
            x, y = int(pos[0]), int(pos[1])
            if 0 <= x < w and 0 <= y < h:
                weights.append(weight_map[y, x])
            else:
                weights.append(0.0)

        return np.array(weights)


class AdaptiveQualityMapper:
    """
    Adaptive quality mapping that adjusts parameters based on image statistics.
    """

    def __init__(
        self,
        classifier: PatchQualityClassifier,
        patch_size: int = 32,
        device: Optional[torch.device] = None
    ):
        self.classifier = classifier
        self.patch_size = patch_size
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.classifier.to(self.device)
        self.classifier.eval()

    def compute_adaptive_params(
        self,
        quality_scores: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute adaptive alpha and beta based on quality distribution.

        Args:
            quality_scores: Array of patch quality scores

        Returns:
            Tuple of (alpha, beta)
        """
        mean_q = np.mean(quality_scores)
        std_q = np.std(quality_scores)

        # Adaptive beta: center around median quality
        beta = np.median(quality_scores)

        # Adaptive alpha: steeper if quality varies a lot
        if std_q > 0:
            alpha = 5.0 / std_q  # Inverse relationship
        else:
            alpha = 10.0

        # Clamp values
        alpha = np.clip(alpha, 5.0, 20.0)
        beta = np.clip(beta, 0.3, 0.7)

        return alpha, beta

    def compute_maps(
        self,
        image: Union[np.ndarray, torch.Tensor],
        mask: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> Dict[str, Union[np.ndarray, float]]:
        """
        Compute quality and weight maps with adaptive parameters.

        Returns:
            Dictionary with maps and computed parameters
        """
        # Create basic mapper for quality computation
        basic_mapper = QualityWeightMapper(
            self.classifier,
            self.patch_size,
            stride=self.patch_size,  # Non-overlapping for stats
            device=self.device
        )

        # Get quality map
        quality_map = basic_mapper.compute_quality_map(image, mask)

        # Compute adaptive parameters
        valid_scores = quality_map[quality_map > 0]
        if len(valid_scores) > 0:
            alpha, beta = self.compute_adaptive_params(valid_scores)
        else:
            alpha, beta = 10.0, 0.5

        # Compute weight map with adaptive params
        weight_map = basic_mapper.compute_weight_map(quality_map, alpha, beta)

        return {
            'quality_map': quality_map,
            'weight_map': weight_map,
            'alpha': alpha,
            'beta': beta
        }


def visualize_quality_maps(
    image: np.ndarray,
    quality_map: np.ndarray,
    weight_map: np.ndarray,
    inpainting_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Create visualization of quality assessment results.

    Args:
        image: Original fingerprint image
        quality_map: Quality map
        weight_map: Weight map
        inpainting_mask: Optional inpainting mask

    Returns:
        Visualization image
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    n_plots = 4 if inpainting_mask is not None else 3

    fig, axes = plt.subplots(1, n_plots, figsize=(4 * n_plots, 4))

    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    # Quality map
    im1 = axes[1].imshow(quality_map, cmap='RdYlGn', vmin=0, vmax=1)
    axes[1].set_title('Quality Map')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # Weight map
    im2 = axes[2].imshow(weight_map, cmap='hot', vmin=0, vmax=1)
    axes[2].set_title('Weight Map')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    # Inpainting mask
    if inpainting_mask is not None:
        axes[3].imshow(inpainting_mask, cmap='gray')
        axes[3].set_title('Inpainting Mask')
        axes[3].axis('off')

    plt.tight_layout()

    # Convert to image
    fig.canvas.draw()
    vis_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_image = vis_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close()

    return vis_image
