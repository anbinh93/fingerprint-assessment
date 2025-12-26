"""FVC (Fingerprint Verification Competition) dataset loaders."""

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from .base_dataset import BaseFingerDataset


class FVCDataset(BaseFingerDataset):
    """
    Dataset loader for FVC2000, FVC2002, and FVC2004 datasets.

    FVC datasets structure:
        FVC200X/
            DB1_B/  (or DB1_A for training set)
                1_1.tif
                1_2.tif
                ...
                1_8.tif  (8 impressions per finger)
                2_1.tif
                ...
                100_8.tif  (100 fingers in DB_B, 110 in DB_A)
            DB2_B/
            DB3_B/
            DB4_B/

    Naming convention: {finger_id}_{impression_id}.{ext}
    """

    SUPPORTED_VERSIONS = ['FVC2000', 'FVC2002', 'FVC2004']
    DATABASES = ['DB1', 'DB2', 'DB3', 'DB4']
    SUBSETS = {'A': 110, 'B': 100}  # A: 110 fingers, B: 100 fingers
    IMPRESSIONS_PER_FINGER = 8

    def __init__(
        self,
        root: Union[str, Path],
        version: str = "FVC2002",
        database: str = "DB1",
        subset: str = "B",
        split: str = "train",
        train_ratio: float = 0.8,
        transform: Optional[Callable] = None,
        seed: int = 42
    ):
        """
        Initialize FVC dataset.

        Args:
            root: Root directory containing FVC datasets
            version: FVC version ('FVC2000', 'FVC2002', 'FVC2004')
            database: Database to use ('DB1', 'DB2', 'DB3', 'DB4')
            subset: Subset to use ('A' for training, 'B' for testing)
            split: Data split ('train', 'val', 'test')
            train_ratio: Ratio of training data (for train/val split)
            transform: Transform to apply to images
            seed: Random seed for train/val split
        """
        self.version = version
        self.database = database
        self.subset = subset
        self.train_ratio = train_ratio
        self.seed = seed

        if version not in self.SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported version: {version}. Must be one of {self.SUPPORTED_VERSIONS}")
        if database not in self.DATABASES:
            raise ValueError(f"Unsupported database: {database}. Must be one of {self.DATABASES}")
        if subset not in self.SUBSETS:
            raise ValueError(f"Unsupported subset: {subset}. Must be 'A' or 'B'")

        super().__init__(root, split, transform)

    def _load_dataset(self) -> None:
        """Load FVC dataset samples."""
        # Construct dataset path
        dataset_dir = self.root / self.version / f"{self.database}_{self.subset}"

        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {dataset_dir}\n"
                f"Expected structure: {self.root}/{self.version}/{self.database}_{self.subset}/"
            )

        # Find all fingerprint images
        extensions = ['*.tif', '*.tiff', '*.bmp', '*.png', '*.jpg']
        image_files = []
        for ext in extensions:
            image_files.extend(dataset_dir.glob(ext))

        # Parse filenames and create samples
        all_samples = []
        pattern = re.compile(r'(\d+)_(\d+)\.')

        for img_path in sorted(image_files):
            match = pattern.search(img_path.name)
            if match:
                finger_id = int(match.group(1))
                impression_id = int(match.group(2))
                all_samples.append({
                    'path': img_path,
                    'finger_id': finger_id,
                    'impression_id': impression_id,
                    'subject_id': finger_id,  # In FVC, finger_id is the subject
                    'label': finger_id - 1,  # 0-indexed label
                })

        # Split into train/val/test
        np.random.seed(self.seed)
        unique_fingers = list(set(s['finger_id'] for s in all_samples))
        np.random.shuffle(unique_fingers)

        n_train = int(len(unique_fingers) * self.train_ratio)
        n_val = int(len(unique_fingers) * (1 - self.train_ratio) / 2)

        if self.split == 'train':
            selected_fingers = set(unique_fingers[:n_train])
        elif self.split == 'val':
            selected_fingers = set(unique_fingers[n_train:n_train + n_val])
        else:  # test
            selected_fingers = set(unique_fingers[n_train + n_val:])

        self.samples = [s for s in all_samples if s['finger_id'] in selected_fingers]
        self.classes = sorted(list(set(s['label'] for s in self.samples)))

        # Store dataset info
        self.num_fingers = len(selected_fingers)
        self.num_impressions = self.IMPRESSIONS_PER_FINGER

    def get_fvc_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """
        Generate FVC protocol pairs for evaluation.

        FVC Protocol:
        - Genuine: Each finger's first impression vs all other impressions
          Total: 100 fingers * 7 comparisons = 700 per DB
          Or: C(8,2) * 100 = 2800 genuine per DB
        - Impostor: First impression of each finger vs first impression of all other fingers
          Total: C(100,2) = 4950 impostor per DB

        Returns:
            Tuple of (genuine_pairs, impostor_pairs) as sample indices
        """
        # Group samples by finger
        finger_samples: Dict[int, List[int]] = {}
        for i, sample in enumerate(self.samples):
            finger_id = sample['finger_id']
            if finger_id not in finger_samples:
                finger_samples[finger_id] = []
            finger_samples[finger_id].append(i)

        genuine_pairs = []
        impostor_pairs = []

        fingers = sorted(finger_samples.keys())

        # Generate genuine pairs: all pairs within same finger
        for finger_id in fingers:
            indices = finger_samples[finger_id]
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    genuine_pairs.append((indices[i], indices[j]))

        # Generate impostor pairs: first impression of each finger vs first of others
        for i, finger1 in enumerate(fingers):
            for finger2 in fingers[i + 1:]:
                # Use first available impression for each finger
                idx1 = finger_samples[finger1][0]
                idx2 = finger_samples[finger2][0]
                impostor_pairs.append((idx1, idx2))

        return genuine_pairs, impostor_pairs


class FVCPatchDataset(Dataset):
    """
    Dataset for extracting and classifying patches from FVC images.

    Used for training the patch quality classifier.
    """

    def __init__(
        self,
        root: Union[str, Path],
        version: str = "FVC2002",
        database: str = "DB1",
        subset: str = "B",
        patch_size: int = 32,
        stride: int = 16,
        labels_file: Optional[Union[str, Path]] = None,
        transform: Optional[Callable] = None
    ):
        """
        Initialize FVC patch dataset.

        Args:
            root: Root directory containing FVC datasets
            version: FVC version
            database: Database to use
            subset: Subset to use
            patch_size: Size of patches to extract
            stride: Stride for patch extraction
            labels_file: Path to file containing patch quality labels
            transform: Transform to apply to patches
        """
        self.root = Path(root)
        self.version = version
        self.database = database
        self.subset = subset
        self.patch_size = patch_size
        self.stride = stride
        self.transform = transform

        # Load the base dataset
        self.base_dataset = FVCDataset(
            root, version, database, subset,
            split='train', transform=None
        )

        # Load or generate labels
        self.labels_file = Path(labels_file) if labels_file else None
        self.patches: List[Dict] = []
        self._extract_patches()

    def _extract_patches(self) -> None:
        """Extract patches from all images."""
        for idx in range(len(self.base_dataset)):
            sample = self.base_dataset[idx]
            image = sample['image']  # (H, W) numpy array

            h, w = image.shape
            for y in range(0, h - self.patch_size + 1, self.stride):
                for x in range(0, w - self.patch_size + 1, self.stride):
                    patch = image[y:y + self.patch_size, x:x + self.patch_size]

                    # Compute automatic quality label based on simple metrics
                    label = self._compute_quality_label(patch)

                    self.patches.append({
                        'image_idx': idx,
                        'position': (y, x),
                        'patch': patch,
                        'label': label,
                        'finger_id': sample['label']
                    })

    def _compute_quality_label(self, patch: np.ndarray) -> int:
        """
        Compute automatic quality label for a patch.

        Uses simple heuristics as proxy labels:
        - Good (0): High contrast, clear ridge structure
        - Bad (1): Low contrast or noisy
        - Ugly (2): Very low contrast, likely background or damaged

        Args:
            patch: Patch image (H, W)

        Returns:
            Quality label (0: good, 1: bad, 2: ugly)
        """
        # Compute variance (measure of contrast)
        variance = np.var(patch)

        # Compute gradient magnitude (measure of edge strength)
        gy, gx = np.gradient(patch)
        gradient_mag = np.sqrt(gx**2 + gy**2).mean()

        # Simple thresholding for quality classification
        if variance > 0.02 and gradient_mag > 0.05:
            return 0  # Good
        elif variance > 0.005 and gradient_mag > 0.02:
            return 1  # Bad
        else:
            return 2  # Ugly

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        patch_info = self.patches[index]
        patch = patch_info['patch']
        label = patch_info['label']

        if self.transform is not None:
            patch = self.transform(patch)
        else:
            patch = torch.from_numpy(patch).unsqueeze(0).float()

        return {
            'patch': patch,
            'label': torch.tensor(label, dtype=torch.long),
            'position': torch.tensor(patch_info['position']),
            'image_idx': patch_info['image_idx']
        }

    def get_class_distribution(self) -> Dict[int, int]:
        """Get the distribution of quality labels."""
        distribution = {0: 0, 1: 0, 2: 0}
        for patch_info in self.patches:
            distribution[patch_info['label']] += 1
        return distribution
