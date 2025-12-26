"""Patch extraction utilities for fingerprint images."""

import numpy as np
from typing import Generator, List, Optional, Tuple, Union
import torch


class PatchExtractor:
    """
    Extract patches from fingerprint images with optional overlap.

    Used for patch-based quality assessment and feature extraction.
    """

    def __init__(
        self,
        patch_size: int = 32,
        stride: Optional[int] = None,
        padding: str = 'valid'
    ):
        """
        Initialize patch extractor.

        Args:
            patch_size: Size of square patches to extract
            stride: Stride between patches (default: patch_size for no overlap)
            padding: 'valid' (no padding) or 'same' (pad to cover full image)
        """
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size
        self.padding = padding

    def extract(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        min_foreground_ratio: float = 0.5
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Extract patches from image.

        Args:
            image: Input image (H, W) or (H, W, C)
            mask: Optional foreground mask. Patches with less than
                  min_foreground_ratio foreground are skipped.
            min_foreground_ratio: Minimum ratio of foreground pixels in patch

        Returns:
            Tuple of (patches array, list of (y, x) positions)
        """
        h, w = image.shape[:2]

        # Apply padding if needed
        if self.padding == 'same':
            pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
            pad_w = (self.patch_size - w % self.patch_size) % self.patch_size

            if len(image.shape) == 3:
                image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
            else:
                image = np.pad(image, ((0, pad_h), (0, pad_w)), mode='constant')

            if mask is not None:
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant')

            h, w = image.shape[:2]

        patches = []
        positions = []

        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                # Check foreground ratio if mask provided
                if mask is not None:
                    patch_mask = mask[y:y + self.patch_size, x:x + self.patch_size]
                    fg_ratio = patch_mask.sum() / (self.patch_size ** 2)
                    if fg_ratio < min_foreground_ratio:
                        continue

                patch = image[y:y + self.patch_size, x:x + self.patch_size]
                patches.append(patch)
                positions.append((y, x))

        if len(patches) == 0:
            return np.array([]), []

        return np.array(patches), positions

    def extract_with_overlap(
        self,
        image: np.ndarray,
        overlap: float = 0.5
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Extract patches with specified overlap ratio.

        Args:
            image: Input image
            overlap: Overlap ratio (0 to 1)

        Returns:
            Tuple of (patches array, list of positions)
        """
        effective_stride = int(self.patch_size * (1 - overlap))
        self.stride = max(1, effective_stride)
        return self.extract(image)

    def reconstruct(
        self,
        patches: np.ndarray,
        positions: List[Tuple[int, int]],
        output_shape: Tuple[int, int],
        aggregation: str = 'mean'
    ) -> np.ndarray:
        """
        Reconstruct image from patches.

        Args:
            patches: Array of patches (N, H, W) or (N, H, W, C)
            positions: List of (y, x) positions for each patch
            output_shape: Shape of output image (H, W)
            aggregation: 'mean', 'max', or 'last' for overlapping regions

        Returns:
            Reconstructed image
        """
        h, w = output_shape
        is_grayscale = len(patches.shape) == 3

        if is_grayscale:
            output = np.zeros((h, w), dtype=np.float64)
            counts = np.zeros((h, w), dtype=np.float64)
        else:
            c = patches.shape[-1]
            output = np.zeros((h, w, c), dtype=np.float64)
            counts = np.zeros((h, w, 1), dtype=np.float64)

        for patch, (y, x) in zip(patches, positions):
            y2, x2 = min(y + self.patch_size, h), min(x + self.patch_size, w)
            patch_h, patch_w = y2 - y, x2 - x

            if aggregation == 'mean':
                output[y:y2, x:x2] += patch[:patch_h, :patch_w]
                if is_grayscale:
                    counts[y:y2, x:x2] += 1
                else:
                    counts[y:y2, x:x2, 0] += 1
            elif aggregation == 'max':
                output[y:y2, x:x2] = np.maximum(output[y:y2, x:x2], patch[:patch_h, :patch_w])
            else:  # last
                output[y:y2, x:x2] = patch[:patch_h, :patch_w]

        if aggregation == 'mean':
            counts = np.maximum(counts, 1)  # Avoid division by zero
            output = output / counts

        return output.astype(np.float32)

    def iter_patches(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        min_foreground_ratio: float = 0.5
    ) -> Generator[Tuple[np.ndarray, Tuple[int, int]], None, None]:
        """
        Iterate over patches as a generator (memory efficient).

        Args:
            image: Input image
            mask: Optional foreground mask
            min_foreground_ratio: Minimum foreground ratio

        Yields:
            Tuple of (patch, (y, x) position)
        """
        h, w = image.shape[:2]

        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                if mask is not None:
                    patch_mask = mask[y:y + self.patch_size, x:x + self.patch_size]
                    fg_ratio = patch_mask.sum() / (self.patch_size ** 2)
                    if fg_ratio < min_foreground_ratio:
                        continue

                patch = image[y:y + self.patch_size, x:x + self.patch_size]
                yield patch, (y, x)


class PatchExtractorTorch:
    """
    PyTorch-based patch extractor using unfold operation.

    More efficient for batch processing on GPU.
    """

    def __init__(
        self,
        patch_size: int = 32,
        stride: Optional[int] = None
    ):
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size

    def extract(
        self,
        image: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extract patches using unfold.

        Args:
            image: Input tensor (B, C, H, W) or (C, H, W) or (H, W)

        Returns:
            Tuple of (patches tensor, grid shape (n_h, n_w))
        """
        # Handle different input shapes
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.dim() == 3:
            image = image.unsqueeze(0)

        B, C, H, W = image.shape

        # Use unfold to extract patches
        patches = image.unfold(2, self.patch_size, self.stride)
        patches = patches.unfold(3, self.patch_size, self.stride)

        # patches shape: (B, C, n_h, n_w, patch_size, patch_size)
        n_h, n_w = patches.shape[2], patches.shape[3]

        # Reshape to (B, n_patches, C, patch_size, patch_size)
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(B, n_h * n_w, C, self.patch_size, self.patch_size)

        return patches, (n_h, n_w)

    def reconstruct(
        self,
        patches: torch.Tensor,
        grid_shape: Tuple[int, int],
        output_shape: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Reconstruct image from patches using fold.

        Args:
            patches: Patches tensor (B, n_patches, C, patch_size, patch_size)
            grid_shape: Grid shape (n_h, n_w)
            output_shape: Output shape (H, W)

        Returns:
            Reconstructed image tensor (B, C, H, W)
        """
        B, N, C, pH, pW = patches.shape
        n_h, n_w = grid_shape
        H, W = output_shape

        # Reshape patches for fold operation
        patches = patches.reshape(B, n_h, n_w, C, pH, pW)
        patches = patches.permute(0, 3, 1, 4, 2, 5)  # (B, C, n_h, pH, n_w, pW)
        patches = patches.reshape(B, C * pH * pW, n_h * n_w)

        # Use fold
        output = torch.nn.functional.fold(
            patches,
            output_size=(H, W),
            kernel_size=(self.patch_size, self.patch_size),
            stride=(self.stride, self.stride)
        )

        # Normalize by counting overlaps
        ones = torch.ones_like(patches)
        counts = torch.nn.functional.fold(
            ones,
            output_size=(H, W),
            kernel_size=(self.patch_size, self.patch_size),
            stride=(self.stride, self.stride)
        )

        return output / counts.clamp(min=1)
