"""Evaluation metrics for fingerprint matching."""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import interpolate


def compute_eer(
    genuine_scores: List[float],
    impostor_scores: List[float],
    num_thresholds: int = 10000
) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER).

    EER is the point where False Accept Rate equals False Reject Rate.

    Args:
        genuine_scores: Scores from genuine (same-finger) comparisons
        impostor_scores: Scores from impostor (different-finger) comparisons
        num_thresholds: Number of thresholds to test

    Returns:
        Tuple of (EER percentage, threshold at EER)
    """
    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    # Get threshold range
    all_scores = np.concatenate([genuine, impostor])
    thresholds = np.linspace(all_scores.min(), all_scores.max(), num_thresholds)

    # Compute FAR and FRR at each threshold
    far = np.array([np.mean(impostor >= t) for t in thresholds])
    frr = np.array([np.mean(genuine < t) for t in thresholds])

    # Find intersection (EER)
    diff = np.abs(far - frr)
    idx = np.argmin(diff)

    eer = (far[idx] + frr[idx]) / 2
    eer_threshold = thresholds[idx]

    return eer * 100, eer_threshold


def compute_fmr_fnmr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    threshold: float
) -> Tuple[float, float]:
    """
    Compute FMR (False Match Rate) and FNMR (False Non-Match Rate) at given threshold.

    Args:
        genuine_scores: Scores from genuine comparisons
        impostor_scores: Scores from impostor comparisons
        threshold: Decision threshold

    Returns:
        Tuple of (FMR percentage, FNMR percentage)
    """
    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    # FMR: proportion of impostor comparisons above threshold
    fmr = np.mean(impostor >= threshold) * 100

    # FNMR: proportion of genuine comparisons below threshold
    fnmr = np.mean(genuine < threshold) * 100

    return fmr, fnmr


def compute_det_curve(
    genuine_scores: List[float],
    impostor_scores: List[float],
    num_thresholds: int = 1000
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Detection Error Tradeoff (DET) curve.

    Args:
        genuine_scores: Scores from genuine comparisons
        impostor_scores: Scores from impostor comparisons
        num_thresholds: Number of thresholds

    Returns:
        Tuple of (FMR array, FNMR array, thresholds array)
    """
    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    all_scores = np.concatenate([genuine, impostor])
    thresholds = np.linspace(all_scores.min(), all_scores.max(), num_thresholds)

    fmr = np.array([np.mean(impostor >= t) for t in thresholds])
    fnmr = np.array([np.mean(genuine < t) for t in thresholds])

    return fmr, fnmr, thresholds


def compute_fmr_at_fnmr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    target_fnmr: float
) -> Tuple[float, float]:
    """
    Compute FMR at a specific FNMR operating point.

    Args:
        genuine_scores: Scores from genuine comparisons
        impostor_scores: Scores from impostor comparisons
        target_fnmr: Target FNMR (e.g., 0.001 for 0.1%)

    Returns:
        Tuple of (FMR at target FNMR, threshold)
    """
    fmr, fnmr, thresholds = compute_det_curve(genuine_scores, impostor_scores)

    # Interpolate to find FMR at target FNMR
    try:
        f = interpolate.interp1d(fnmr, fmr, bounds_error=False, fill_value='extrapolate')
        fmr_at_fnmr = float(f(target_fnmr))
    except ValueError:
        fmr_at_fnmr = np.nan

    # Find threshold
    idx = np.argmin(np.abs(fnmr - target_fnmr))
    threshold = thresholds[idx]

    return fmr_at_fnmr * 100, threshold


def compute_fnmr_at_fmr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    target_fmr: float
) -> Tuple[float, float]:
    """
    Compute FNMR at a specific FMR operating point (e.g., ZeroFMR).

    Args:
        genuine_scores: Scores from genuine comparisons
        impostor_scores: Scores from impostor comparisons
        target_fmr: Target FMR (e.g., 0 for ZeroFMR)

    Returns:
        Tuple of (FNMR at target FMR, threshold)
    """
    fmr, fnmr, thresholds = compute_det_curve(genuine_scores, impostor_scores)

    # Find threshold where FMR <= target
    valid_indices = np.where(fmr <= target_fmr)[0]

    if len(valid_indices) == 0:
        return 100.0, thresholds[-1]

    idx = valid_indices[0]
    return fnmr[idx] * 100, thresholds[idx]


def compute_all_metrics(
    genuine_scores: List[float],
    impostor_scores: List[float]
) -> Dict[str, float]:
    """
    Compute all standard fingerprint matching metrics.

    Args:
        genuine_scores: Scores from genuine comparisons
        impostor_scores: Scores from impostor comparisons

    Returns:
        Dictionary with all metrics
    """
    eer, eer_threshold = compute_eer(genuine_scores, impostor_scores)

    fmr100, _ = compute_fmr_at_fnmr(genuine_scores, impostor_scores, 0.01)  # FMR at 1% FNMR
    fmr1000, _ = compute_fmr_at_fnmr(genuine_scores, impostor_scores, 0.001)  # FMR at 0.1% FNMR

    zero_fmr, _ = compute_fnmr_at_fmr(genuine_scores, impostor_scores, 0.0)

    return {
        'EER': eer,
        'EER_threshold': eer_threshold,
        'FMR100': fmr100,
        'FMR1000': fmr1000,
        'ZeroFMR': zero_fmr,
        'num_genuine': len(genuine_scores),
        'num_impostor': len(impostor_scores)
    }


def compute_quality_correlation(
    quality_scores: List[float],
    match_scores: List[float]
) -> float:
    """
    Compute correlation between quality scores and match performance.

    Args:
        quality_scores: Quality scores for each fingerprint
        match_scores: Corresponding match scores (genuine only)

    Returns:
        Pearson correlation coefficient
    """
    quality = np.array(quality_scores)
    match = np.array(match_scores)

    correlation = np.corrcoef(quality, match)[0, 1]
    return correlation


class MetricsReporter:
    """Generate formatted metrics reports."""

    def __init__(self, metrics: Dict[str, float]):
        self.metrics = metrics

    def print_report(self):
        """Print formatted metrics report."""
        print("\n" + "=" * 50)
        print("FINGERPRINT MATCHING EVALUATION REPORT")
        print("=" * 50)

        print(f"\nEqual Error Rate (EER): {self.metrics['EER']:.2f}%")
        print(f"EER Threshold: {self.metrics['EER_threshold']:.4f}")

        print(f"\nFMR100 (FMR at 1% FNMR): {self.metrics['FMR100']:.4f}%")
        print(f"FMR1000 (FMR at 0.1% FNMR): {self.metrics['FMR1000']:.4f}%")
        print(f"ZeroFMR (FNMR at 0% FMR): {self.metrics['ZeroFMR']:.2f}%")

        print(f"\nTest Set Size:")
        print(f"  Genuine comparisons: {self.metrics['num_genuine']}")
        print(f"  Impostor comparisons: {self.metrics['num_impostor']}")

        print("=" * 50 + "\n")

    def to_dict(self) -> Dict[str, float]:
        """Return metrics as dictionary."""
        return self.metrics

    def save(self, path: str):
        """Save metrics to file."""
        import json
        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
