"""Base dataset class for fingerprint data."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class BaseFingerDataset(Dataset, ABC):
    """
    Abstract base class for fingerprint datasets.

    All fingerprint datasets should inherit from this class.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None
    ):
        """
        Initialize the dataset.

        Args:
            root: Root directory of the dataset
            split: Data split ('train', 'val', 'test')
            transform: Transform to apply to images
            target_transform: Transform to apply to targets/labels
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        # To be populated by subclasses
        self.samples: List[Dict[str, Any]] = []
        self.classes: List[str] = []

        self._load_dataset()

    @abstractmethod
    def _load_dataset(self) -> None:
        """Load dataset samples. Must be implemented by subclasses."""
        pass

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a sample from the dataset.

        Args:
            index: Sample index

        Returns:
            Dictionary containing:
                - image: Fingerprint image tensor
                - label: Subject ID or class label
                - path: Original image path
                - Any additional metadata
        """
        sample = self.samples[index]
        image = self._load_image(sample['path'])

        if self.transform is not None:
            image = self.transform(image)

        result = {
            'image': image,
            'label': sample.get('label', -1),
            'path': str(sample['path']),
        }

        # Add any additional metadata
        for key, value in sample.items():
            if key not in ['path', 'label']:
                result[key] = value

        return result

    def _load_image(self, path: Union[str, Path]) -> np.ndarray:
        """
        Load an image from disk.

        Args:
            path: Path to the image

        Returns:
            Image as numpy array (H, W) for grayscale
        """
        image = Image.open(path).convert('L')
        return np.array(image, dtype=np.float32) / 255.0

    def get_subject_samples(self, subject_id: int) -> List[int]:
        """
        Get all sample indices for a specific subject.

        Args:
            subject_id: Subject identifier

        Returns:
            List of sample indices belonging to the subject
        """
        return [i for i, s in enumerate(self.samples) if s.get('subject_id') == subject_id]

    def get_pairs(
        self,
        num_genuine: int = 1000,
        num_impostor: int = 1000,
        seed: Optional[int] = None
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """
        Generate genuine and impostor pairs for matching evaluation.

        Args:
            num_genuine: Number of genuine pairs to generate
            num_impostor: Number of impostor pairs to generate
            seed: Random seed for reproducibility

        Returns:
            Tuple of (genuine_pairs, impostor_pairs)
        """
        if seed is not None:
            np.random.seed(seed)

        # Group samples by subject
        subject_samples: Dict[int, List[int]] = {}
        for i, sample in enumerate(self.samples):
            subj_id = sample.get('subject_id', sample.get('label', i))
            if subj_id not in subject_samples:
                subject_samples[subj_id] = []
            subject_samples[subj_id].append(i)

        # Generate genuine pairs (same subject)
        genuine_pairs = []
        subjects_with_multiple = [s for s, indices in subject_samples.items() if len(indices) >= 2]

        while len(genuine_pairs) < num_genuine and subjects_with_multiple:
            subj = np.random.choice(subjects_with_multiple)
            indices = subject_samples[subj]
            if len(indices) >= 2:
                i, j = np.random.choice(len(indices), size=2, replace=False)
                genuine_pairs.append((indices[i], indices[j]))

        # Generate impostor pairs (different subjects)
        impostor_pairs = []
        all_subjects = list(subject_samples.keys())

        while len(impostor_pairs) < num_impostor and len(all_subjects) >= 2:
            subj1, subj2 = np.random.choice(all_subjects, size=2, replace=False)
            idx1 = np.random.choice(subject_samples[subj1])
            idx2 = np.random.choice(subject_samples[subj2])
            impostor_pairs.append((idx1, idx2))

        return genuine_pairs, impostor_pairs


class SegmentationDataset(BaseFingerDataset):
    """Dataset for fingerprint segmentation with mask labels."""

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        mask_dir: Optional[Union[str, Path]] = None
    ):
        self.mask_dir = Path(mask_dir) if mask_dir else None
        super().__init__(root, split, transform)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        result = super().__getitem__(index)

        # Load mask if available
        if self.mask_dir:
            mask_path = self.mask_dir / Path(result['path']).name
            if mask_path.exists():
                mask = self._load_image(mask_path)
                mask = (mask > 0.5).astype(np.float32)
                result['mask'] = torch.from_numpy(mask).unsqueeze(0)

        return result


class PatchDataset(Dataset):
    """Dataset for patch-level quality classification."""

    def __init__(
        self,
        patches: np.ndarray,
        labels: np.ndarray,
        transform: Optional[Callable] = None
    ):
        """
        Initialize patch dataset.

        Args:
            patches: Array of patches (N, H, W)
            labels: Array of labels (N,) - 0: good, 1: bad, 2: ugly
            transform: Transform to apply to patches
        """
        self.patches = patches
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        patch = self.patches[index]
        label = self.labels[index]

        if self.transform is not None:
            patch = self.transform(patch)
        else:
            patch = torch.from_numpy(patch).unsqueeze(0).float()

        return {
            'patch': patch,
            'label': torch.tensor(label, dtype=torch.long)
        }
