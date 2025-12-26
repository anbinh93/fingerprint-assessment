"""FVC benchmark evaluation."""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

import torch

from .metrics import compute_all_metrics, MetricsReporter


class FVCBenchmark:
    """
    FVC (Fingerprint Verification Competition) protocol benchmark.

    Implements standard FVC evaluation protocol:
    - Genuine: All pairs from same finger
    - Impostor: First impression of each finger vs first of others
    """

    def __init__(
        self,
        matcher,
        dataset,
        quality_mapper=None,
        restorer=None,
        device: Optional[torch.device] = None
    ):
        """
        Initialize FVC benchmark.

        Args:
            matcher: Fingerprint matcher (WeightedMCCMatcher)
            dataset: FVC dataset
            quality_mapper: Optional quality map generator
            restorer: Optional fingerprint restorer
            device: Device for inference
        """
        self.matcher = matcher
        self.dataset = dataset
        self.quality_mapper = quality_mapper
        self.restorer = restorer
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def run_evaluation(
        self,
        use_restoration: bool = False,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Run full FVC evaluation.

        Args:
            use_restoration: Whether to apply Stage 2 restoration
            verbose: Print progress

        Returns:
            Dictionary with evaluation metrics
        """
        # Get pairs
        genuine_pairs, impostor_pairs = self.dataset.get_fvc_pairs()

        if verbose:
            print(f"Genuine pairs: {len(genuine_pairs)}")
            print(f"Impostor pairs: {len(impostor_pairs)}")

        # Compute scores
        genuine_scores = self._compute_scores(genuine_pairs, use_restoration, verbose, "Genuine")
        impostor_scores = self._compute_scores(impostor_pairs, use_restoration, verbose, "Impostor")

        # Compute metrics
        metrics = compute_all_metrics(genuine_scores, impostor_scores)

        if verbose:
            reporter = MetricsReporter(metrics)
            reporter.print_report()

        return metrics

    def _compute_scores(
        self,
        pairs: List[Tuple[int, int]],
        use_restoration: bool,
        verbose: bool,
        desc: str
    ) -> List[float]:
        """Compute matching scores for pairs."""
        scores = []

        iterator = tqdm(pairs, desc=desc) if verbose else pairs

        for idx1, idx2 in iterator:
            sample1 = self.dataset[idx1]
            sample2 = self.dataset[idx2]

            image1 = sample1['image']
            image2 = sample2['image']

            # Get quality maps if available
            weight_map1 = None
            weight_map2 = None

            if self.quality_mapper is not None:
                maps1 = self.quality_mapper.compute_maps(image1)
                maps2 = self.quality_mapper.compute_maps(image2)
                weight_map1 = maps1['weight_map']
                weight_map2 = maps2['weight_map']

                # Apply restoration if enabled
                if use_restoration and self.restorer is not None:
                    result1 = self.restorer.restore(image1, maps1['quality_map'])
                    result2 = self.restorer.restore(image2, maps2['quality_map'])
                    image1 = result1['restored_image']
                    image2 = result2['restored_image']

            # Compute match score
            result = self.matcher.match(
                image1, image2,
                weight_map1, weight_map2
            )

            scores.append(result['score'])

        return scores

    def compare_methods(
        self,
        verbose: bool = True
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare baseline vs quality-weighted vs restoration methods.

        Returns:
            Dictionary with metrics for each method
        """
        results = {}

        # Baseline (no quality weighting, no restoration)
        if verbose:
            print("\n=== Evaluating Baseline ===")

        original_mapper = self.quality_mapper
        original_restorer = self.restorer
        self.quality_mapper = None
        self.restorer = None

        results['baseline'] = self.run_evaluation(use_restoration=False, verbose=verbose)

        # Quality-weighted matching
        if original_mapper is not None:
            if verbose:
                print("\n=== Evaluating Quality-Weighted ===")

            self.quality_mapper = original_mapper
            results['quality_weighted'] = self.run_evaluation(use_restoration=False, verbose=verbose)

        # With restoration
        if original_restorer is not None:
            if verbose:
                print("\n=== Evaluating With Restoration ===")

            self.restorer = original_restorer
            results['with_restoration'] = self.run_evaluation(use_restoration=True, verbose=verbose)

        # Restore original settings
        self.quality_mapper = original_mapper
        self.restorer = original_restorer

        # Print comparison
        if verbose:
            self._print_comparison(results)

        return results

    def _print_comparison(self, results: Dict[str, Dict[str, float]]):
        """Print method comparison."""
        print("\n" + "=" * 70)
        print("METHOD COMPARISON")
        print("=" * 70)

        headers = ["Method", "EER", "FMR100", "FMR1000", "ZeroFMR"]
        print(f"{'Method':<20} {'EER':>10} {'FMR100':>12} {'FMR1000':>12} {'ZeroFMR':>12}")
        print("-" * 70)

        for method, metrics in results.items():
            print(
                f"{method:<20} "
                f"{metrics['EER']:>9.2f}% "
                f"{metrics['FMR100']:>11.4f}% "
                f"{metrics['FMR1000']:>11.4f}% "
                f"{metrics['ZeroFMR']:>11.2f}%"
            )

        print("=" * 70)


class QualityAnalysis:
    """Analyze quality distribution and impact."""

    def __init__(self, dataset, quality_mapper):
        self.dataset = dataset
        self.quality_mapper = quality_mapper

    def analyze_quality_distribution(self) -> Dict[str, float]:
        """Analyze quality score distribution across dataset."""
        all_quality_scores = []

        for i in tqdm(range(len(self.dataset)), desc="Analyzing quality"):
            sample = self.dataset[i]
            image = sample['image']

            maps = self.quality_mapper.compute_maps(image)
            quality_map = maps['quality_map']

            # Average quality for this image
            avg_quality = quality_map[quality_map > 0].mean()
            all_quality_scores.append(avg_quality)

        scores = np.array(all_quality_scores)

        return {
            'mean': scores.mean(),
            'std': scores.std(),
            'min': scores.min(),
            'max': scores.max(),
            'median': np.median(scores),
            'q1': np.percentile(scores, 25),
            'q3': np.percentile(scores, 75)
        }

    def analyze_restoration_coverage(
        self,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Analyze what percentage of each image needs restoration."""
        coverage_ratios = []

        for i in tqdm(range(len(self.dataset)), desc="Analyzing restoration"):
            sample = self.dataset[i]
            image = sample['image']

            maps = self.quality_mapper.compute_maps(image)
            quality_map = maps['quality_map']

            # Ratio of pixels below threshold
            total_pixels = (quality_map > 0).sum()
            low_quality_pixels = ((quality_map > 0) & (quality_map < threshold)).sum()

            if total_pixels > 0:
                coverage_ratios.append(low_quality_pixels / total_pixels)

        ratios = np.array(coverage_ratios)

        return {
            'mean_coverage': ratios.mean(),
            'std_coverage': ratios.std(),
            'max_coverage': ratios.max(),
            'images_needing_restoration': (ratios > 0.1).sum() / len(ratios)
        }
