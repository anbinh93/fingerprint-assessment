"""Full fingerprint restoration pipeline combining VQ-VAE and Transformer."""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union

from .vqvae import FingerprintVQVAE
from .transformer import MaskedFingerprintTransformer


class FingerprintRestorer:
    """
    Complete fingerprint restoration pipeline.

    Combines:
    1. VQ-VAE for tokenization/detokenization
    2. Transformer for masked token prediction
    3. Harmonization for blending restored regions

    Workflow:
    1. Encode fingerprint to tokens via VQ-VAE
    2. Mask tokens in low-quality regions (from Stage 1)
    3. Predict masked tokens via Transformer
    4. Decode tokens back to image
    5. Blend restored regions with original
    """

    def __init__(
        self,
        vqvae: FingerprintVQVAE,
        transformer: MaskedFingerprintTransformer,
        quality_threshold: float = 0.5,
        restoration_weight: float = 0.6,
        blend_mode: str = 'alpha',
        device: Optional[torch.device] = None
    ):
        """
        Initialize restoration pipeline.

        Args:
            vqvae: Trained VQ-VAE model
            transformer: Trained masked transformer
            quality_threshold: Quality score below which regions are restored
            restoration_weight: Weight for minutiae in restored regions
            blend_mode: 'alpha', 'poisson', or 'hard'
            device: Device to run inference on
        """
        self.vqvae = vqvae
        self.transformer = transformer
        self.quality_threshold = quality_threshold
        self.restoration_weight = restoration_weight
        self.blend_mode = blend_mode
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.vqvae.to(self.device)
        self.transformer.to(self.device)
        self.vqvae.eval()
        self.transformer.eval()

    def create_token_mask(
        self,
        quality_map: Union[np.ndarray, torch.Tensor],
        token_grid_size: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Create token-level mask from pixel-level quality map.

        Args:
            quality_map: Quality map (H, W) with values in [0, 1]
            token_grid_size: Size of token grid (h, w)

        Returns:
            Boolean mask (h, w) - True where tokens should be masked
        """
        if isinstance(quality_map, np.ndarray):
            quality_map = torch.from_numpy(quality_map)

        quality_map = quality_map.to(self.device)

        # Downsample quality map to token resolution
        h, w = token_grid_size
        if quality_map.dim() == 2:
            quality_map = quality_map.unsqueeze(0).unsqueeze(0)

        quality_tokens = F.adaptive_avg_pool2d(quality_map, (h, w))
        quality_tokens = quality_tokens.squeeze()

        # Create mask where quality is below threshold
        mask = quality_tokens < self.quality_threshold

        return mask

    def restore(
        self,
        image: Union[np.ndarray, torch.Tensor],
        quality_map: Union[np.ndarray, torch.Tensor],
        num_iterations: int = 10,
        temperature: float = 0.8
    ) -> Dict[str, Union[torch.Tensor, np.ndarray]]:
        """
        Restore low-quality regions of fingerprint image.

        Args:
            image: Input fingerprint image (H, W) or (1, 1, H, W)
            quality_map: Quality map (H, W)
            num_iterations: Number of transformer iterations
            temperature: Sampling temperature

        Returns:
            Dictionary with:
                - restored_image: Full restored image
                - original_tokens: Original token indices
                - predicted_tokens: Predicted token indices
                - token_mask: Mask of restored tokens
                - restoration_mask: Pixel-level restoration mask
        """
        # Prepare input
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)

        image = image.to(self.device)

        # Tokenize
        with torch.no_grad():
            tokens = self.vqvae.tokenize(image)

        B, h, w = tokens.shape

        # Create token mask
        token_mask = self.create_token_mask(quality_map, (h, w))
        token_mask = token_mask.unsqueeze(0)  # Add batch dimension

        # Store original tokens
        original_tokens = tokens.clone()

        # Predict masked tokens
        with torch.no_grad():
            predicted_tokens = self.transformer.iterative_predict(
                tokens,
                token_mask,
                num_iterations=num_iterations
            )

        # Decode restored tokens to image
        with torch.no_grad():
            restored_image = self.vqvae.detokenize(predicted_tokens)

        # Create pixel-level restoration mask
        restoration_mask = F.interpolate(
            token_mask.float().unsqueeze(1),
            size=image.shape[2:],
            mode='nearest'
        ).squeeze()

        # Blend restored and original images
        final_image = self._blend_images(
            image.squeeze(),
            restored_image.squeeze(),
            restoration_mask
        )

        return {
            'restored_image': final_image.cpu().numpy() if isinstance(final_image, torch.Tensor) else final_image,
            'original_tokens': original_tokens.cpu(),
            'predicted_tokens': predicted_tokens.cpu(),
            'token_mask': token_mask.cpu(),
            'restoration_mask': restoration_mask.cpu().numpy() if isinstance(restoration_mask, torch.Tensor) else restoration_mask
        }

    def _blend_images(
        self,
        original: torch.Tensor,
        restored: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Blend original and restored images.

        Args:
            original: Original image (H, W)
            restored: Restored image (H, W)
            mask: Restoration mask (H, W)

        Returns:
            Blended image
        """
        if self.blend_mode == 'hard':
            # Hard replacement
            blended = original.clone()
            blended[mask > 0.5] = restored[mask > 0.5]

        elif self.blend_mode == 'alpha':
            # Alpha blending with smooth mask
            smooth_mask = self._smooth_mask(mask)
            blended = original * (1 - smooth_mask) + restored * smooth_mask

        elif self.blend_mode == 'poisson':
            # Poisson blending (using OpenCV)
            blended = self._poisson_blend(original, restored, mask)

        else:
            blended = restored

        return blended

    def _smooth_mask(
        self,
        mask: torch.Tensor,
        kernel_size: int = 5
    ) -> torch.Tensor:
        """Apply Gaussian smoothing to mask for soft blending."""
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)

        # Create Gaussian kernel
        sigma = kernel_size / 6.0
        x = torch.arange(kernel_size, device=mask.device).float() - kernel_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        kernel = gauss.unsqueeze(0) * gauss.unsqueeze(1)
        kernel = kernel / kernel.sum()
        kernel = kernel.unsqueeze(0).unsqueeze(0)

        # Apply convolution
        padding = kernel_size // 2
        smooth = F.conv2d(mask.float(), kernel, padding=padding)

        return smooth.squeeze()

    def _poisson_blend(
        self,
        original: torch.Tensor,
        restored: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """Poisson seamless blending using OpenCV."""
        try:
            import cv2
        except ImportError:
            # Fall back to alpha blend if OpenCV not available
            return self._blend_images(original, restored, mask)

        # Convert to numpy and uint8
        original_np = (original.cpu().numpy() * 255).astype(np.uint8)
        restored_np = (restored.cpu().numpy() * 255).astype(np.uint8)
        mask_np = (mask.cpu().numpy() * 255).astype(np.uint8)

        # Find center of mask
        moments = cv2.moments(mask_np)
        if moments['m00'] > 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            cy, cx = mask_np.shape[0] // 2, mask_np.shape[1] // 2

        # Convert to 3-channel for seamless clone
        original_3ch = cv2.cvtColor(original_np, cv2.COLOR_GRAY2BGR)
        restored_3ch = cv2.cvtColor(restored_np, cv2.COLOR_GRAY2BGR)

        # Poisson blend
        try:
            blended_3ch = cv2.seamlessClone(
                restored_3ch, original_3ch, mask_np,
                (cx, cy), cv2.NORMAL_CLONE
            )
            blended = cv2.cvtColor(blended_3ch, cv2.COLOR_BGR2GRAY)
        except cv2.error:
            # Fall back if seamless clone fails
            blended = original_np.copy()
            blended[mask_np > 127] = restored_np[mask_np > 127]

        # Convert back to tensor
        blended = torch.from_numpy(blended.astype(np.float32) / 255.0)
        return blended.to(self.device)

    def get_restoration_weights(
        self,
        token_mask: torch.Tensor,
        image_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Get per-pixel weights for restored regions.

        Minutiae in restored regions get lower weight.

        Args:
            token_mask: Token-level mask
            image_shape: Output image shape (H, W)

        Returns:
            Weight map (H, W)
        """
        # Upsample token mask to image resolution
        if token_mask.dim() == 2:
            token_mask = token_mask.unsqueeze(0).unsqueeze(0)

        weight_map = F.interpolate(
            token_mask.float(),
            size=image_shape,
            mode='bilinear',
            align_corners=True
        ).squeeze()

        # Restored regions get lower weight
        weights = torch.ones_like(weight_map)
        weights[weight_map > 0.5] = self.restoration_weight

        return weights.cpu().numpy()


class BatchRestorer:
    """Batch processing wrapper for fingerprint restoration."""

    def __init__(
        self,
        restorer: FingerprintRestorer,
        batch_size: int = 4
    ):
        self.restorer = restorer
        self.batch_size = batch_size

    def restore_batch(
        self,
        images: np.ndarray,
        quality_maps: np.ndarray,
        **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Restore a batch of fingerprint images.

        Args:
            images: Batch of images (N, H, W)
            quality_maps: Batch of quality maps (N, H, W)

        Returns:
            Dictionary with batched results
        """
        n_images = len(images)
        results = {
            'restored_images': [],
            'restoration_masks': []
        }

        for i in range(0, n_images, self.batch_size):
            batch_images = images[i:i + self.batch_size]
            batch_quality = quality_maps[i:i + self.batch_size]

            for img, qmap in zip(batch_images, batch_quality):
                result = self.restorer.restore(img, qmap, **kwargs)
                results['restored_images'].append(result['restored_image'])
                results['restoration_masks'].append(result['restoration_mask'])

        results['restored_images'] = np.stack(results['restored_images'])
        results['restoration_masks'] = np.stack(results['restoration_masks'])

        return results


def visualize_restoration(
    original: np.ndarray,
    restored: np.ndarray,
    quality_map: np.ndarray,
    restoration_mask: np.ndarray
) -> np.ndarray:
    """
    Create visualization of restoration results.

    Args:
        original: Original image
        restored: Restored image
        quality_map: Quality map
        restoration_mask: Mask of restored regions

    Returns:
        Visualization image
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(quality_map, cmap='RdYlGn', vmin=0, vmax=1)
    axes[0, 1].set_title('Quality Map')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(restoration_mask, cmap='Reds')
    axes[1, 0].set_title('Restoration Mask')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(restored, cmap='gray')
    axes[1, 1].set_title('Restored')
    axes[1, 1].axis('off')

    plt.tight_layout()

    # Convert to image array
    fig.canvas.draw()
    vis_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_image = vis_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close()

    return vis_image
