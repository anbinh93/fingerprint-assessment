"""Data augmentation for fingerprint images."""

import numpy as np
from typing import Dict, Optional, Tuple, Union
from scipy import ndimage
import cv2


class FingerprintAugmentation:
    """
    Augmentation pipeline specifically designed for fingerprint images.

    Includes augmentations that preserve fingerprint ridge structure
    while adding realistic variations.
    """

    def __init__(
        self,
        rotation_range: float = 15.0,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        translation_range: float = 0.1,
        elastic_alpha: float = 50.0,
        elastic_sigma: float = 5.0,
        noise_std: float = 0.02,
        brightness_range: Tuple[float, float] = (-0.1, 0.1),
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        blur_prob: float = 0.2,
        blur_kernel_range: Tuple[int, int] = (3, 7),
        occlusion_prob: float = 0.1,
        occlusion_size_range: Tuple[float, float] = (0.05, 0.15),
        prob: float = 0.5
    ):
        """
        Initialize augmentation pipeline.

        Args:
            rotation_range: Maximum rotation angle in degrees
            scale_range: Min and max scale factors
            translation_range: Maximum translation as fraction of image size
            elastic_alpha: Elastic deformation intensity
            elastic_sigma: Elastic deformation smoothness
            noise_std: Standard deviation of Gaussian noise
            brightness_range: Range for brightness adjustment
            contrast_range: Range for contrast adjustment
            blur_prob: Probability of applying blur
            blur_kernel_range: Range for blur kernel size
            occlusion_prob: Probability of applying random occlusion
            occlusion_size_range: Range for occlusion size as fraction of image
            prob: Probability of applying each augmentation
        """
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.translation_range = translation_range
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.noise_std = noise_std
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.blur_prob = blur_prob
        self.blur_kernel_range = blur_kernel_range
        self.occlusion_prob = occlusion_prob
        self.occlusion_size_range = occlusion_size_range
        self.prob = prob

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Apply augmentations to image.

        Args:
            image: Input image (H, W) or (H, W, C)
            mask: Optional segmentation mask

        Returns:
            Augmented image (and mask if provided)
        """
        augmented = image.copy()
        aug_mask = mask.copy() if mask is not None else None

        # Geometric augmentations
        if np.random.random() < self.prob:
            augmented, aug_mask = self._rotate(augmented, aug_mask)

        if np.random.random() < self.prob:
            augmented, aug_mask = self._scale(augmented, aug_mask)

        if np.random.random() < self.prob:
            augmented, aug_mask = self._translate(augmented, aug_mask)

        if np.random.random() < self.prob:
            augmented = self._elastic_transform(augmented)

        # Intensity augmentations
        if np.random.random() < self.prob:
            augmented = self._adjust_brightness(augmented)

        if np.random.random() < self.prob:
            augmented = self._adjust_contrast(augmented)

        if np.random.random() < self.prob:
            augmented = self._add_noise(augmented)

        # Quality degradation augmentations
        if np.random.random() < self.blur_prob:
            augmented = self._blur(augmented)

        if np.random.random() < self.occlusion_prob:
            augmented = self._add_occlusion(augmented)

        if mask is not None:
            return augmented, aug_mask
        return augmented

    def _rotate(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply random rotation."""
        angle = np.random.uniform(-self.rotation_range, self.rotation_range)

        rotated = ndimage.rotate(image, angle, reshape=False, mode='constant', cval=0)

        if mask is not None:
            mask = ndimage.rotate(mask, angle, reshape=False, mode='constant', cval=0)

        return rotated, mask

    def _scale(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply random scaling."""
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])

        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)

        scaled = cv2.resize(image, (new_w, new_h))

        # Crop or pad to original size
        if scale > 1:
            # Crop center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            scaled = scaled[start_h:start_h + h, start_w:start_w + w]
        else:
            # Pad
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded = np.zeros_like(image)
            padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = scaled
            scaled = padded

        if mask is not None:
            mask_scaled = cv2.resize(mask, (new_w, new_h))
            if scale > 1:
                mask = mask_scaled[start_h:start_h + h, start_w:start_w + w]
            else:
                mask_padded = np.zeros_like(mask)
                mask_padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = mask_scaled
                mask = mask_padded

        return scaled, mask

    def _translate(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply random translation."""
        h, w = image.shape[:2]
        max_tx = int(w * self.translation_range)
        max_ty = int(h * self.translation_range)

        tx = np.random.randint(-max_tx, max_tx + 1)
        ty = np.random.randint(-max_ty, max_ty + 1)

        M = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if mask is not None:
            mask = cv2.warpAffine(mask, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        return translated, mask

    def _elastic_transform(self, image: np.ndarray) -> np.ndarray:
        """Apply elastic deformation."""
        h, w = image.shape[:2]

        # Random displacement fields
        dx = np.random.randn(h, w) * self.elastic_alpha
        dy = np.random.randn(h, w) * self.elastic_alpha

        # Smooth displacement fields
        dx = ndimage.gaussian_filter(dx, self.elastic_sigma)
        dy = ndimage.gaussian_filter(dy, self.elastic_sigma)

        # Create meshgrid
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        x = x.astype(np.float32)
        y = y.astype(np.float32)

        # Apply displacement
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        # Remap
        transformed = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        return transformed

    def _adjust_brightness(self, image: np.ndarray) -> np.ndarray:
        """Adjust image brightness."""
        delta = np.random.uniform(self.brightness_range[0], self.brightness_range[1])
        return np.clip(image + delta, 0, 1)

    def _adjust_contrast(self, image: np.ndarray) -> np.ndarray:
        """Adjust image contrast."""
        factor = np.random.uniform(self.contrast_range[0], self.contrast_range[1])
        mean = image.mean()
        return np.clip((image - mean) * factor + mean, 0, 1)

    def _add_noise(self, image: np.ndarray) -> np.ndarray:
        """Add Gaussian noise."""
        noise = np.random.randn(*image.shape) * self.noise_std
        return np.clip(image + noise, 0, 1)

    def _blur(self, image: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur."""
        kernel_size = np.random.randint(self.blur_kernel_range[0], self.blur_kernel_range[1] + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    def _add_occlusion(self, image: np.ndarray) -> np.ndarray:
        """Add random rectangular occlusion."""
        h, w = image.shape[:2]
        occluded = image.copy()

        # Random occlusion size
        occ_h = int(h * np.random.uniform(self.occlusion_size_range[0], self.occlusion_size_range[1]))
        occ_w = int(w * np.random.uniform(self.occlusion_size_range[0], self.occlusion_size_range[1]))

        # Random position
        y = np.random.randint(0, h - occ_h)
        x = np.random.randint(0, w - occ_w)

        # Fill with mean value or random
        fill_value = np.random.choice([0, image.mean(), 1])
        occluded[y:y + occ_h, x:x + occ_w] = fill_value

        return occluded


class PatchAugmentation:
    """Simpler augmentation for patches during quality classifier training."""

    def __init__(
        self,
        rotation_range: float = 10.0,
        flip_prob: float = 0.5,
        noise_std: float = 0.01,
        brightness_range: Tuple[float, float] = (-0.05, 0.05)
    ):
        self.rotation_range = rotation_range
        self.flip_prob = flip_prob
        self.noise_std = noise_std
        self.brightness_range = brightness_range

    def __call__(self, patch: np.ndarray) -> np.ndarray:
        """Apply augmentations to patch."""
        augmented = patch.copy()

        # Random rotation
        angle = np.random.uniform(-self.rotation_range, self.rotation_range)
        augmented = ndimage.rotate(augmented, angle, reshape=False, mode='constant', cval=0)

        # Random flip
        if np.random.random() < self.flip_prob:
            augmented = np.fliplr(augmented)
        if np.random.random() < self.flip_prob:
            augmented = np.flipud(augmented)

        # Brightness adjustment
        delta = np.random.uniform(self.brightness_range[0], self.brightness_range[1])
        augmented = np.clip(augmented + delta, 0, 1)

        # Add noise
        if np.random.random() < 0.5:
            noise = np.random.randn(*augmented.shape) * self.noise_std
            augmented = np.clip(augmented + noise, 0, 1)

        return augmented
