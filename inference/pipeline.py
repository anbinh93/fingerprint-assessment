"""Full inference pipeline for fingerprint processing and matching."""

import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image


class FingerprintPipeline:
    """
    Complete fingerprint processing pipeline.

    Combines all stages:
    1. ROI segmentation (U-Net)
    2. Quality assessment (Patch CNN)
    3. Weight map generation
    4. Optional restoration (VQ-VAE + Transformer)
    5. Minutiae extraction
    6. Weighted MCC matching
    """

    def __init__(
        self,
        segmentation_model=None,
        quality_classifier=None,
        vqvae_model=None,
        transformer_model=None,
        device: Optional[torch.device] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize pipeline.

        Args:
            segmentation_model: U-Net for ROI segmentation
            quality_classifier: CNN for patch quality
            vqvae_model: VQ-VAE for tokenization
            transformer_model: Transformer for restoration
            device: Compute device
            config: Pipeline configuration
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = config or {}

        # Models
        self.segmentation_model = segmentation_model
        self.quality_classifier = quality_classifier
        self.vqvae = vqvae_model
        self.transformer = transformer_model

        # Move models to device
        self._setup_models()

        # Lazy-loaded components
        self._quality_mapper = None
        self._restorer = None
        self._matcher = None

    def _setup_models(self):
        """Move models to device and set to eval mode."""
        if self.segmentation_model is not None:
            self.segmentation_model.to(self.device)
            self.segmentation_model.eval()

        if self.quality_classifier is not None:
            self.quality_classifier.to(self.device)
            self.quality_classifier.eval()

        if self.vqvae is not None:
            self.vqvae.to(self.device)
            self.vqvae.eval()

        if self.transformer is not None:
            self.transformer.to(self.device)
            self.transformer.eval()

    @property
    def quality_mapper(self):
        """Lazy-load quality mapper."""
        if self._quality_mapper is None and self.quality_classifier is not None:
            from models.stage1 import QualityWeightMapper
            self._quality_mapper = QualityWeightMapper(
                self.quality_classifier,
                patch_size=self.config.get('patch_size', 32),
                stride=self.config.get('stride', 16),
                alpha=self.config.get('alpha', 10.0),
                beta=self.config.get('beta', 0.5),
                device=self.device
            )
        return self._quality_mapper

    @property
    def restorer(self):
        """Lazy-load restorer."""
        if self._restorer is None and self.vqvae is not None and self.transformer is not None:
            from models.stage2 import FingerprintRestorer
            self._restorer = FingerprintRestorer(
                self.vqvae,
                self.transformer,
                quality_threshold=self.config.get('quality_threshold', 0.5),
                restoration_weight=self.config.get('restoration_weight', 0.6),
                device=self.device
            )
        return self._restorer

    @property
    def matcher(self):
        """Lazy-load matcher."""
        if self._matcher is None:
            from models.matching import WeightedMCCMatcher
            self._matcher = WeightedMCCMatcher(
                similarity_threshold=self.config.get('similarity_threshold', 0.3),
                restoration_weight=self.config.get('restoration_weight', 0.6)
            )
        return self._matcher

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_dir: Union[str, Path],
        device: Optional[torch.device] = None,
        config: Optional[Dict] = None
    ) -> 'FingerprintPipeline':
        """
        Load pipeline from checkpoint directory.

        Expected structure:
            checkpoint_dir/
                stage1/
                    segmentation/best_model.pth
                    classifier/best_model.pth
                stage2/
                    vqvae/best_model.pth
                    transformer/best_model.pth
        """
        checkpoint_dir = Path(checkpoint_dir)
        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load Stage 1 models
        segmentation_model = None
        seg_path = checkpoint_dir / "stage1" / "segmentation" / "best_model.pth"
        if seg_path.exists():
            from models.stage1 import FingerprintUNet
            segmentation_model = FingerprintUNet()
            checkpoint = torch.load(seg_path, map_location=device)
            segmentation_model.load_state_dict(checkpoint['model_state_dict'])

        quality_classifier = None
        clf_path = checkpoint_dir / "stage1" / "classifier" / "best_model.pth"
        if clf_path.exists():
            from models.stage1 import PatchQualityClassifier
            quality_classifier = PatchQualityClassifier()
            checkpoint = torch.load(clf_path, map_location=device)
            quality_classifier.load_state_dict(checkpoint['model_state_dict'])

        # Load Stage 2 models
        vqvae_model = None
        vqvae_path = checkpoint_dir / "stage2" / "vqvae" / "best_model.pth"
        if vqvae_path.exists():
            from models.stage2 import FingerprintVQVAE
            vqvae_model = FingerprintVQVAE()
            checkpoint = torch.load(vqvae_path, map_location=device)
            vqvae_model.load_state_dict(checkpoint['model_state_dict'])

        transformer_model = None
        tfm_path = checkpoint_dir / "stage2" / "transformer" / "best_model.pth"
        if tfm_path.exists():
            from models.stage2 import MaskedFingerprintTransformer
            transformer_model = MaskedFingerprintTransformer()
            checkpoint = torch.load(tfm_path, map_location=device)
            transformer_model.load_state_dict(checkpoint['model_state_dict'])

        return cls(
            segmentation_model=segmentation_model,
            quality_classifier=quality_classifier,
            vqvae_model=vqvae_model,
            transformer_model=transformer_model,
            device=device,
            config=config
        )

    def load_image(self, path: Union[str, Path]) -> np.ndarray:
        """Load and preprocess fingerprint image."""
        image = Image.open(path).convert('L')
        image = np.array(image, dtype=np.float32) / 255.0
        return image

    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        Segment ROI from fingerprint image.

        Args:
            image: Grayscale image (H, W)

        Returns:
            Binary mask (H, W)
        """
        if self.segmentation_model is None:
            # Return full image as ROI if no model
            return np.ones_like(image)

        tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            mask = self.segmentation_model.predict(tensor)

        return mask.squeeze().cpu().numpy()

    def assess_quality(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """
        Assess quality and generate weight map.

        Args:
            image: Grayscale image (H, W)
            mask: Optional ROI mask

        Returns:
            Dictionary with 'quality_map' and 'weight_map'
        """
        if self.quality_mapper is None:
            # Return uniform quality if no model
            return {
                'quality_map': np.ones_like(image),
                'weight_map': np.ones_like(image)
            }

        tensor = torch.from_numpy(image).float()
        return self.quality_mapper.compute_maps(tensor, mask)

    def restore(
        self,
        image: np.ndarray,
        quality_map: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        Restore low-quality regions.

        Args:
            image: Grayscale image (H, W)
            quality_map: Quality map (H, W)

        Returns:
            Dictionary with restoration results
        """
        if self.restorer is None:
            return {
                'restored_image': image,
                'restoration_mask': np.zeros_like(image)
            }

        return self.restorer.restore(image, quality_map)

    def process(
        self,
        image: Union[str, Path, np.ndarray],
        restore: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Full processing pipeline for single fingerprint.

        Args:
            image: Image path or array
            restore: Whether to apply restoration

        Returns:
            Dictionary with all processing results
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            image = self.load_image(image)

        results = {'original': image}

        # Stage 1: Segmentation
        mask = self.segment(image)
        results['mask'] = mask

        # Stage 1: Quality assessment
        quality_results = self.assess_quality(image, mask)
        results['quality_map'] = quality_results['quality_map']
        results['weight_map'] = quality_results['weight_map']

        # Stage 2: Restoration (optional)
        if restore and self.restorer is not None:
            restoration_results = self.restore(image, results['quality_map'])
            results['restored_image'] = restoration_results['restored_image']
            results['restoration_mask'] = restoration_results['restoration_mask']
        else:
            results['restored_image'] = image
            results['restoration_mask'] = np.zeros_like(image)

        return results

    def match(
        self,
        image1: Union[str, Path, np.ndarray],
        image2: Union[str, Path, np.ndarray],
        restore: bool = True
    ) -> Dict:
        """
        Match two fingerprints.

        Args:
            image1: First fingerprint
            image2: Second fingerprint
            restore: Whether to apply restoration

        Returns:
            Dictionary with matching results
        """
        # Process both images
        results1 = self.process(image1, restore=restore)
        results2 = self.process(image2, restore=restore)

        # Match
        match_result = self.matcher.match(
            results1['restored_image'],
            results2['restored_image'],
            results1['weight_map'],
            results2['weight_map']
        )

        return {
            'score': match_result['score'],
            'results1': results1,
            'results2': results2,
            'match_details': match_result
        }

    def match_1_to_n(
        self,
        probe: Union[str, Path, np.ndarray],
        gallery: List[Union[str, Path, np.ndarray]],
        restore: bool = True,
        top_k: int = 5
    ) -> List[Dict]:
        """
        1:N matching - find best matches in gallery.

        Args:
            probe: Probe fingerprint
            gallery: List of gallery fingerprints
            restore: Whether to apply restoration
            top_k: Number of top matches to return

        Returns:
            List of top matches with scores
        """
        # Process probe
        probe_results = self.process(probe, restore=restore)

        # Match against gallery
        scores = []
        for i, gallery_item in enumerate(gallery):
            gallery_results = self.process(gallery_item, restore=restore)

            match_result = self.matcher.match(
                probe_results['restored_image'],
                gallery_results['restored_image'],
                probe_results['weight_map'],
                gallery_results['weight_map']
            )

            scores.append({
                'index': i,
                'score': match_result['score']
            })

        # Sort by score and return top-k
        scores.sort(key=lambda x: x['score'], reverse=True)
        return scores[:top_k]
