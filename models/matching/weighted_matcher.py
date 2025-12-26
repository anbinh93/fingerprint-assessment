"""Weighted MCC-based fingerprint matching."""

import numpy as np
from typing import Dict, List, Optional, Tuple

from .minutiae_extractor import Minutia, MinutiaeExtractor
from .mcc import MCCDescriptor, MinutiaeCylinderCode, MCCSimilarity, compute_local_similarity_matrix


class WeightedMCCMatcher:
    """
    Fingerprint matching using weighted Minutiae Cylinder Codes.

    Implements the quality-weighted matching formula:
    Score = Σ(Sim(C_i, C_j) * w_i * w_j) / Σ(w_i * w_j)

    This ensures minutiae in low-quality or restored regions
    have less impact on the final matching score.
    """

    def __init__(
        self,
        mcc_params: Optional[Dict] = None,
        similarity_threshold: float = 0.3,
        max_matches: int = 50,
        restoration_weight: float = 0.6
    ):
        """
        Initialize weighted matcher.

        Args:
            mcc_params: Parameters for MCC descriptor
            similarity_threshold: Minimum similarity to consider a match
            max_matches: Maximum number of minutiae pairs to use
            restoration_weight: Weight for minutiae in restored regions
        """
        mcc_params = mcc_params or {}
        self.mcc = MCCDescriptor(**mcc_params)
        self.similarity_threshold = similarity_threshold
        self.max_matches = max_matches
        self.restoration_weight = restoration_weight

    def compute_match_score(
        self,
        minutiae1: List[Minutia],
        minutiae2: List[Minutia],
        weights1: Optional[np.ndarray] = None,
        weights2: Optional[np.ndarray] = None,
        image_shape: Tuple[int, int] = (256, 256)
    ) -> float:
        """
        Compute weighted matching score between two fingerprints.

        Args:
            minutiae1: Minutiae from first fingerprint
            minutiae2: Minutiae from second fingerprint
            weights1: Quality weights for first set
            weights2: Quality weights for second set
            image_shape: Image dimensions

        Returns:
            Matching score in [0, 1]
        """
        if len(minutiae1) == 0 or len(minutiae2) == 0:
            return 0.0

        # Default weights if not provided
        if weights1 is None:
            weights1 = np.array([m.quality for m in minutiae1])
        if weights2 is None:
            weights2 = np.array([m.quality for m in minutiae2])

        # Compute MCC descriptors
        descriptors1 = self.mcc.compute_all_descriptors(
            minutiae1, image_shape, weights1
        )
        descriptors2 = self.mcc.compute_all_descriptors(
            minutiae2, image_shape, weights2
        )

        # Compute similarity matrix
        sim_matrix = compute_local_similarity_matrix(descriptors1, descriptors2)

        # Apply weighted matching
        score = self._weighted_score(
            sim_matrix, weights1, weights2
        )

        return score

    def _weighted_score(
        self,
        sim_matrix: np.ndarray,
        weights1: np.ndarray,
        weights2: np.ndarray
    ) -> float:
        """
        Compute weighted matching score from similarity matrix.

        Score = Σ(Sim(C_i, C_j) * w_i * w_j) / Σ(w_i * w_j)

        Args:
            sim_matrix: Pairwise similarity matrix (n1, n2)
            weights1: Weights for first set
            weights2: Weights for second set

        Returns:
            Weighted matching score
        """
        n1, n2 = sim_matrix.shape

        # Find best matches using greedy assignment
        matches = self._find_best_matches(sim_matrix)

        if len(matches) == 0:
            return 0.0

        # Compute weighted score
        numerator = 0.0
        denominator = 0.0

        for i, j, sim in matches:
            w_i = weights1[i]
            w_j = weights2[j]

            numerator += sim * w_i * w_j
            denominator += w_i * w_j

        if denominator == 0:
            return 0.0

        return numerator / denominator

    def _find_best_matches(
        self,
        sim_matrix: np.ndarray
    ) -> List[Tuple[int, int, float]]:
        """
        Find best matching pairs using greedy assignment.

        Args:
            sim_matrix: Similarity matrix

        Returns:
            List of (idx1, idx2, similarity) tuples
        """
        n1, n2 = sim_matrix.shape
        matches = []

        # Create flat index pairs
        flat_indices = []
        for i in range(n1):
            for j in range(n2):
                if sim_matrix[i, j] >= self.similarity_threshold:
                    flat_indices.append((i, j, sim_matrix[i, j]))

        # Sort by similarity (descending)
        flat_indices.sort(key=lambda x: x[2], reverse=True)

        # Greedy assignment
        used1 = set()
        used2 = set()

        for i, j, sim in flat_indices:
            if i not in used1 and j not in used2:
                matches.append((i, j, sim))
                used1.add(i)
                used2.add(j)

                if len(matches) >= self.max_matches:
                    break

        return matches

    def match(
        self,
        image1: np.ndarray,
        image2: np.ndarray,
        weight_map1: Optional[np.ndarray] = None,
        weight_map2: Optional[np.ndarray] = None,
        mask1: Optional[np.ndarray] = None,
        mask2: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Full matching pipeline for two fingerprint images.

        Args:
            image1: First fingerprint image
            image2: Second fingerprint image
            weight_map1: Quality weight map for first image
            weight_map2: Quality weight map for second image
            mask1: ROI mask for first image
            mask2: ROI mask for second image

        Returns:
            Dictionary with matching results
        """
        extractor = MinutiaeExtractor()

        # Extract minutiae
        minutiae1 = extractor.extract(image1, mask1)
        minutiae2 = extractor.extract(image2, mask2)

        # Assign weights
        if weight_map1 is not None:
            minutiae1 = extractor.assign_weights(minutiae1, weight_map1)
        if weight_map2 is not None:
            minutiae2 = extractor.assign_weights(minutiae2, weight_map2)

        weights1 = np.array([m.quality for m in minutiae1])
        weights2 = np.array([m.quality for m in minutiae2])

        # Compute matching score
        score = self.compute_match_score(
            minutiae1, minutiae2,
            weights1, weights2,
            image1.shape
        )

        return {
            'score': score,
            'num_minutiae_1': len(minutiae1),
            'num_minutiae_2': len(minutiae2),
            'minutiae_1': minutiae1,
            'minutiae_2': minutiae2,
            'weights_1': weights1,
            'weights_2': weights2
        }


class LocalSimilaritySort(WeightedMCCMatcher):
    """
    Matching using Local Similarity Sort (LSS) relaxation.

    Improves robustness by considering neighborhood consistency.
    """

    def __init__(
        self,
        num_neighbors: int = 5,
        relaxation: float = 0.2,
        **kwargs
    ):
        """
        Initialize LSS matcher.

        Args:
            num_neighbors: Number of neighbors for consistency check
            relaxation: Relaxation factor for threshold
        """
        super().__init__(**kwargs)
        self.num_neighbors = num_neighbors
        self.relaxation = relaxation

    def _find_best_matches(
        self,
        sim_matrix: np.ndarray
    ) -> List[Tuple[int, int, float]]:
        """Find matches using LSS-based selection."""
        n1, n2 = sim_matrix.shape

        # Initial matches (all above threshold)
        candidates = []
        for i in range(n1):
            for j in range(n2):
                if sim_matrix[i, j] >= self.similarity_threshold:
                    candidates.append((i, j, sim_matrix[i, j]))

        if len(candidates) == 0:
            return []

        # Sort by similarity
        candidates.sort(key=lambda x: x[2], reverse=True)

        # LSS selection
        matches = []
        used1 = set()
        used2 = set()

        for i, j, sim in candidates:
            if i in used1 or j in used2:
                continue

            # Check neighborhood consistency
            consistent = self._check_consistency(
                i, j, matches, sim_matrix
            )

            if consistent:
                matches.append((i, j, sim))
                used1.add(i)
                used2.add(j)

                if len(matches) >= self.max_matches:
                    break

        return matches

    def _check_consistency(
        self,
        i: int,
        j: int,
        matches: List[Tuple[int, int, float]],
        sim_matrix: np.ndarray
    ) -> bool:
        """Check if match is consistent with existing matches."""
        if len(matches) < self.num_neighbors:
            return True

        # Get recent matches
        recent = matches[-self.num_neighbors:]

        # Check consistency
        consistent_count = 0
        for mi, mj, _ in recent:
            # Simple spatial consistency check
            sim_ij = sim_matrix[i, j]
            sim_mj = sim_matrix[mi, j] if mi < sim_matrix.shape[0] else 0
            sim_im = sim_matrix[i, mj] if mj < sim_matrix.shape[1] else 0

            if sim_ij > sim_mj * (1 - self.relaxation) and \
               sim_ij > sim_im * (1 - self.relaxation):
                consistent_count += 1

        return consistent_count >= len(recent) // 2


def compute_eer(
    genuine_scores: List[float],
    impostor_scores: List[float],
    num_thresholds: int = 1000
) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER).

    Args:
        genuine_scores: Scores from genuine (same-finger) comparisons
        impostor_scores: Scores from impostor (different-finger) comparisons
        num_thresholds: Number of thresholds to test

    Returns:
        Tuple of (EER, threshold at EER)
    """
    all_scores = genuine_scores + impostor_scores
    min_score = min(all_scores)
    max_score = max(all_scores)

    thresholds = np.linspace(min_score, max_score, num_thresholds)

    min_diff = float('inf')
    eer = 0.0
    eer_threshold = 0.0

    for threshold in thresholds:
        # False Accept Rate (impostor scores above threshold)
        far = sum(1 for s in impostor_scores if s >= threshold) / len(impostor_scores)

        # False Reject Rate (genuine scores below threshold)
        frr = sum(1 for s in genuine_scores if s < threshold) / len(genuine_scores)

        diff = abs(far - frr)
        if diff < min_diff:
            min_diff = diff
            eer = (far + frr) / 2
            eer_threshold = threshold

    return eer, eer_threshold
