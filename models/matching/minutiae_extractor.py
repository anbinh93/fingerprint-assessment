"""Minutiae extraction from fingerprint images."""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from scipy import ndimage
import cv2


@dataclass
class Minutia:
    """Represents a single minutia point."""
    x: float
    y: float
    theta: float  # Orientation in radians
    type: str  # 'ending' or 'bifurcation'
    quality: float = 1.0  # Quality score

    def to_array(self) -> np.ndarray:
        """Convert to numpy array [x, y, theta, type_code]."""
        type_code = 0 if self.type == 'ending' else 1
        return np.array([self.x, self.y, self.theta, type_code])


class MinutiaeExtractor:
    """
    Extract minutiae points from fingerprint images.

    Uses crossing number method on skeletonized ridges.
    """

    def __init__(
        self,
        block_size: int = 16,
        min_distance: int = 10,
        border_margin: int = 20,
        quality_threshold: float = 0.3
    ):
        """
        Initialize minutiae extractor.

        Args:
            block_size: Block size for orientation estimation
            min_distance: Minimum distance between minutiae
            border_margin: Margin from image border to ignore
            quality_threshold: Minimum quality to keep minutia
        """
        self.block_size = block_size
        self.min_distance = min_distance
        self.border_margin = border_margin
        self.quality_threshold = quality_threshold

    def extract(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        orientation: Optional[np.ndarray] = None
    ) -> List[Minutia]:
        """
        Extract minutiae from fingerprint image.

        Args:
            image: Grayscale fingerprint image (H, W) in [0, 1]
            mask: Optional ROI mask
            orientation: Optional pre-computed orientation field

        Returns:
            List of detected minutiae
        """
        # Enhance and binarize
        binary = self._binarize(image)

        # Thin to skeleton
        skeleton = self._thin(binary)

        # Apply mask if provided
        if mask is not None:
            skeleton = skeleton * mask

        # Compute orientation if not provided
        if orientation is None:
            orientation = self._compute_orientation(image)

        # Find minutiae using crossing number
        minutiae = self._find_minutiae_cn(skeleton, orientation)

        # Filter by mask and border
        h, w = image.shape
        minutiae = [m for m in minutiae if self._is_valid_location(m, h, w, mask)]

        # Remove spurious minutiae
        minutiae = self._remove_spurious(minutiae, skeleton)

        # Filter by minimum distance
        minutiae = self._filter_by_distance(minutiae)

        return minutiae

    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """Binarize fingerprint image."""
        # Normalize
        image = (image * 255).astype(np.uint8)

        # Adaptive threshold
        binary = cv2.adaptiveThreshold(
            image, 1,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=2
        )

        return binary.astype(np.float32)

    def _thin(self, binary: np.ndarray) -> np.ndarray:
        """Apply morphological thinning."""
        from skimage.morphology import skeletonize

        # Ensure binary is boolean
        binary_bool = binary > 0.5

        # Skeletonize
        skeleton = skeletonize(binary_bool)

        return skeleton.astype(np.float32)

    def _compute_orientation(self, image: np.ndarray) -> np.ndarray:
        """Compute ridge orientation field."""
        # Compute gradients
        gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)

        # Block-wise orientation
        h, w = image.shape
        bh = h // self.block_size
        bw = w // self.block_size

        orientation = np.zeros((bh, bw))

        for i in range(bh):
            for j in range(bw):
                y1, y2 = i * self.block_size, (i + 1) * self.block_size
                x1, x2 = j * self.block_size, (j + 1) * self.block_size

                gxx = np.sum(gx[y1:y2, x1:x2] ** 2)
                gyy = np.sum(gy[y1:y2, x1:x2] ** 2)
                gxy = np.sum(gx[y1:y2, x1:x2] * gy[y1:y2, x1:x2])

                orientation[i, j] = 0.5 * np.arctan2(2 * gxy, gxx - gyy)

        return orientation

    def _find_minutiae_cn(
        self,
        skeleton: np.ndarray,
        orientation: np.ndarray
    ) -> List[Minutia]:
        """Find minutiae using crossing number method."""
        minutiae = []

        h, w = skeleton.shape
        padded = np.pad(skeleton, 1, mode='constant')

        # 8-connectivity offsets (clockwise from right)
        offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1),
                   (0, -1), (1, -1), (1, 0), (1, 1)]

        for y in range(1, h + 1):
            for x in range(1, w + 1):
                if padded[y, x] == 0:
                    continue

                # Compute crossing number
                cn = 0
                for i in range(8):
                    dy1, dx1 = offsets[i]
                    dy2, dx2 = offsets[(i + 1) % 8]
                    cn += abs(int(padded[y + dy1, x + dx1]) - int(padded[y + dy2, x + dx2]))

                cn = cn // 2

                # CN = 1: ridge ending, CN = 3: bifurcation
                if cn == 1 or cn == 3:
                    # Get local orientation
                    by = min((y - 1) // self.block_size, orientation.shape[0] - 1)
                    bx = min((x - 1) // self.block_size, orientation.shape[1] - 1)
                    theta = orientation[by, bx]

                    # Adjust orientation for minutia type
                    if cn == 1:
                        # For ending, direction points away from ridge
                        theta = self._compute_ending_direction(padded, y, x, theta)
                        mtype = 'ending'
                    else:
                        mtype = 'bifurcation'

                    minutiae.append(Minutia(
                        x=x - 1,  # Remove padding offset
                        y=y - 1,
                        theta=theta,
                        type=mtype
                    ))

        return minutiae

    def _compute_ending_direction(
        self,
        skeleton: np.ndarray,
        y: int,
        x: int,
        default_theta: float
    ) -> float:
        """Compute precise direction for ridge ending."""
        # Find connected neighbor
        offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1),
                   (0, -1), (1, -1), (1, 0), (1, 1)]

        for i, (dy, dx) in enumerate(offsets):
            if skeleton[y + dy, x + dx] > 0:
                # Direction from neighbor to ending point
                theta = np.arctan2(-dy, dx)
                return theta

        return default_theta

    def _is_valid_location(
        self,
        minutia: Minutia,
        h: int,
        w: int,
        mask: Optional[np.ndarray]
    ) -> bool:
        """Check if minutia is in valid location."""
        # Check border margin
        if (minutia.x < self.border_margin or minutia.x >= w - self.border_margin or
            minutia.y < self.border_margin or minutia.y >= h - self.border_margin):
            return False

        # Check mask
        if mask is not None:
            if mask[int(minutia.y), int(minutia.x)] < 0.5:
                return False

        return True

    def _remove_spurious(
        self,
        minutiae: List[Minutia],
        skeleton: np.ndarray
    ) -> List[Minutia]:
        """Remove spurious minutiae (spurs, breaks, etc.)."""
        valid = []

        for m in minutiae:
            # Check local ridge structure
            y, x = int(m.y), int(m.x)

            # Count ridge pixels in neighborhood
            y1, y2 = max(0, y - 5), min(skeleton.shape[0], y + 6)
            x1, x2 = max(0, x - 5), min(skeleton.shape[1], x + 6)

            local_region = skeleton[y1:y2, x1:x2]
            ridge_count = np.sum(local_region)

            # Filter based on local structure
            if m.type == 'ending' and ridge_count < 3:
                continue  # Likely noise

            if m.type == 'bifurcation' and ridge_count < 10:
                continue  # Likely noise

            valid.append(m)

        return valid

    def _filter_by_distance(self, minutiae: List[Minutia]) -> List[Minutia]:
        """Filter minutiae that are too close together."""
        if len(minutiae) <= 1:
            return minutiae

        # Sort by quality (keep higher quality)
        minutiae = sorted(minutiae, key=lambda m: m.quality, reverse=True)

        kept = []
        for m in minutiae:
            too_close = False
            for k in kept:
                dist = np.sqrt((m.x - k.x) ** 2 + (m.y - k.y) ** 2)
                if dist < self.min_distance:
                    too_close = True
                    break

            if not too_close:
                kept.append(m)

        return kept

    def assign_weights(
        self,
        minutiae: List[Minutia],
        weight_map: np.ndarray
    ) -> List[Minutia]:
        """
        Assign quality weights to minutiae based on weight map.

        Args:
            minutiae: List of extracted minutiae
            weight_map: Per-pixel weight map (H, W)

        Returns:
            Minutiae with updated quality scores
        """
        h, w = weight_map.shape

        for m in minutiae:
            x, y = int(m.x), int(m.y)
            if 0 <= x < w and 0 <= y < h:
                m.quality = weight_map[y, x]
            else:
                m.quality = 0.0

        return minutiae


def minutiae_to_array(minutiae: List[Minutia]) -> np.ndarray:
    """Convert list of minutiae to numpy array (N, 4)."""
    if len(minutiae) == 0:
        return np.zeros((0, 4))
    return np.array([m.to_array() for m in minutiae])


def array_to_minutiae(arr: np.ndarray) -> List[Minutia]:
    """Convert numpy array (N, 4) to list of minutiae."""
    minutiae = []
    for row in arr:
        minutiae.append(Minutia(
            x=row[0],
            y=row[1],
            theta=row[2],
            type='ending' if row[3] == 0 else 'bifurcation'
        ))
    return minutiae


def visualize_minutiae(
    image: np.ndarray,
    minutiae: List[Minutia],
    show_direction: bool = True
) -> np.ndarray:
    """
    Visualize minutiae on fingerprint image.

    Args:
        image: Grayscale fingerprint image
        minutiae: List of minutiae
        show_direction: Whether to show direction arrows

    Returns:
        RGB visualization image
    """
    # Convert to RGB
    if image.max() <= 1:
        image = (image * 255).astype(np.uint8)
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for m in minutiae:
        x, y = int(m.x), int(m.y)

        # Color based on type
        color = (0, 255, 0) if m.type == 'ending' else (0, 0, 255)

        # Draw circle
        radius = 3
        cv2.circle(vis, (x, y), radius, color, -1)

        # Draw direction
        if show_direction:
            length = 10
            dx = int(length * np.cos(m.theta))
            dy = int(-length * np.sin(m.theta))  # Negative because y-axis is flipped
            cv2.line(vis, (x, y), (x + dx, y + dy), color, 1)

    return vis
