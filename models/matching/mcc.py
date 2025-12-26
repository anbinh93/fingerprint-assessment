"""Minutiae Cylinder Code (MCC) descriptor computation."""

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass

from .minutiae_extractor import Minutia


@dataclass
class MinutiaeCylinderCode:
    """
    MCC descriptor for a minutia.

    The cylinder is a 3D structure encoding spatial and directional
    relationships with neighboring minutiae.
    """
    minutia: Minutia
    cylinder: np.ndarray  # (ns, ns, nd) binary cylinder
    weight: float = 1.0


class MCCDescriptor:
    """
    Computes Minutiae Cylinder Code (MCC) descriptors.

    MCC is a local descriptor that encodes the spatial and directional
    relationships between a minutia and its neighbors.
    """

    def __init__(
        self,
        R: float = 70.0,
        ns: int = 16,
        nd: int = 6,
        sigma_s: float = 7.0,
        sigma_d: float = 0.4,
        min_vc: float = 0.75,
        min_m: int = 2
    ):
        """
        Initialize MCC descriptor.

        Args:
            R: Cylinder radius in pixels
            ns: Number of cells along radial/angular dimensions
            nd: Number of cells along directional dimension
            sigma_s: Spatial Gaussian std
            sigma_d: Directional Gaussian std
            min_vc: Minimum valid cell ratio
            min_m: Minimum number of contributing minutiae
        """
        self.R = R
        self.ns = ns
        self.nd = nd
        self.sigma_s = sigma_s
        self.sigma_d = sigma_d
        self.min_vc = min_vc
        self.min_m = min_m

        # Precompute cell centers
        self._setup_cell_centers()

    def _setup_cell_centers(self):
        """Precompute cell center positions."""
        # Spatial cell centers (ns x ns grid)
        delta_s = 2 * self.R / self.ns
        self.cell_centers_xy = []

        for i in range(self.ns):
            for j in range(self.ns):
                x = -self.R + (i + 0.5) * delta_s
                y = -self.R + (j + 0.5) * delta_s
                self.cell_centers_xy.append((x, y))

        self.cell_centers_xy = np.array(self.cell_centers_xy)

        # Directional cell centers (nd bins over [0, 2*pi])
        self.delta_d = 2 * np.pi / self.nd
        self.cell_centers_d = np.array([
            (k + 0.5) * self.delta_d for k in range(self.nd)
        ])

    def compute_cylinder(
        self,
        minutia: Minutia,
        all_minutiae: List[Minutia],
        image_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Compute MCC cylinder for a minutia.

        Args:
            minutia: Target minutia
            all_minutiae: All minutiae in the fingerprint
            image_shape: Image dimensions (H, W)

        Returns:
            Cylinder descriptor (ns, ns, nd)
        """
        cylinder = np.zeros((self.ns, self.ns, self.nd))

        # Get neighbors within radius
        neighbors = self._get_neighbors(minutia, all_minutiae)

        if len(neighbors) < self.min_m:
            return cylinder

        # Transform neighbor coordinates to local frame
        for neighbor in neighbors:
            # Relative position
            dx = neighbor.x - minutia.x
            dy = neighbor.y - minutia.y

            # Rotate to minutia's local frame
            cos_t = np.cos(-minutia.theta)
            sin_t = np.sin(-minutia.theta)

            local_x = dx * cos_t - dy * sin_t
            local_y = dx * sin_t + dy * cos_t

            # Relative direction
            d_theta = self._angle_diff(neighbor.theta, minutia.theta)

            # Contribute to cells
            self._contribute_to_cylinder(
                cylinder, local_x, local_y, d_theta
            )

        # Normalize
        cylinder = self._normalize_cylinder(cylinder)

        return cylinder

    def _get_neighbors(
        self,
        minutia: Minutia,
        all_minutiae: List[Minutia]
    ) -> List[Minutia]:
        """Get minutiae within radius of target minutia."""
        neighbors = []

        for m in all_minutiae:
            if m is minutia:
                continue

            dist = np.sqrt((m.x - minutia.x) ** 2 + (m.y - minutia.y) ** 2)
            if dist <= self.R:
                neighbors.append(m)

        return neighbors

    def _angle_diff(self, theta1: float, theta2: float) -> float:
        """Compute angular difference in [0, 2*pi)."""
        diff = theta1 - theta2
        while diff < 0:
            diff += 2 * np.pi
        while diff >= 2 * np.pi:
            diff -= 2 * np.pi
        return diff

    def _contribute_to_cylinder(
        self,
        cylinder: np.ndarray,
        x: float,
        y: float,
        theta: float
    ):
        """Add contribution from neighbor to cylinder cells."""
        delta_s = 2 * self.R / self.ns

        for i in range(self.ns):
            for j in range(self.ns):
                # Cell center
                cx = -self.R + (i + 0.5) * delta_s
                cy = -self.R + (j + 0.5) * delta_s

                # Spatial distance
                spatial_dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

                # Spatial contribution (Gaussian)
                spatial_contrib = np.exp(-(spatial_dist ** 2) / (2 * self.sigma_s ** 2))

                if spatial_contrib < 0.01:
                    continue

                for k in range(self.nd):
                    # Directional cell center
                    cd = (k + 0.5) * self.delta_d

                    # Directional distance
                    dir_diff = min(
                        abs(theta - cd),
                        2 * np.pi - abs(theta - cd)
                    )

                    # Directional contribution (Gaussian)
                    dir_contrib = np.exp(-(dir_diff ** 2) / (2 * self.sigma_d ** 2))

                    # Add contribution
                    cylinder[i, j, k] += spatial_contrib * dir_contrib

    def _normalize_cylinder(self, cylinder: np.ndarray) -> np.ndarray:
        """Normalize cylinder to binary representation."""
        # Threshold to binary
        threshold = 0.5
        binary = (cylinder > threshold).astype(np.float32)

        return binary

    def compute_all_descriptors(
        self,
        minutiae: List[Minutia],
        image_shape: Tuple[int, int],
        weights: Optional[np.ndarray] = None
    ) -> List[MinutiaeCylinderCode]:
        """
        Compute MCC descriptors for all minutiae.

        Args:
            minutiae: List of minutiae
            image_shape: Image dimensions
            weights: Optional per-minutia weights

        Returns:
            List of MCC descriptors
        """
        descriptors = []

        for i, m in enumerate(minutiae):
            cylinder = self.compute_cylinder(m, minutiae, image_shape)

            weight = weights[i] if weights is not None else m.quality

            descriptors.append(MinutiaeCylinderCode(
                minutia=m,
                cylinder=cylinder,
                weight=weight
            ))

        return descriptors


class MCCSimilarity:
    """Compute similarity between MCC descriptors."""

    @staticmethod
    def cylinder_similarity(c1: np.ndarray, c2: np.ndarray) -> float:
        """
        Compute similarity between two cylinders.

        Uses binary correlation (Jaccard-like similarity).

        Args:
            c1: First cylinder
            c2: Second cylinder

        Returns:
            Similarity score in [0, 1]
        """
        # Flatten
        c1_flat = c1.flatten()
        c2_flat = c2.flatten()

        # Compute correlation
        intersection = np.sum(c1_flat * c2_flat)
        union = np.sum(c1_flat) + np.sum(c2_flat) - intersection

        if union == 0:
            return 0.0

        return intersection / union

    @staticmethod
    def normalized_similarity(c1: np.ndarray, c2: np.ndarray) -> float:
        """
        Compute normalized cosine similarity.

        Args:
            c1: First cylinder
            c2: Second cylinder

        Returns:
            Similarity score in [0, 1]
        """
        c1_flat = c1.flatten()
        c2_flat = c2.flatten()

        norm1 = np.linalg.norm(c1_flat)
        norm2 = np.linalg.norm(c2_flat)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return np.dot(c1_flat, c2_flat) / (norm1 * norm2)


def compute_local_similarity_matrix(
    descriptors1: List[MinutiaeCylinderCode],
    descriptors2: List[MinutiaeCylinderCode]
) -> np.ndarray:
    """
    Compute pairwise similarity matrix between two sets of MCC descriptors.

    Args:
        descriptors1: First set of descriptors
        descriptors2: Second set of descriptors

    Returns:
        Similarity matrix (n1, n2)
    """
    n1 = len(descriptors1)
    n2 = len(descriptors2)

    similarity_matrix = np.zeros((n1, n2))

    for i, d1 in enumerate(descriptors1):
        for j, d2 in enumerate(descriptors2):
            similarity_matrix[i, j] = MCCSimilarity.cylinder_similarity(
                d1.cylinder, d2.cylinder
            )

    return similarity_matrix
