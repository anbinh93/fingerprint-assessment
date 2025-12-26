"""Fingerprint image normalization and enhancement utilities."""

import numpy as np
from scipy import ndimage
from typing import Tuple, Optional


def normalize_image(
    image: np.ndarray,
    mean: float = 0.5,
    std: float = 0.2
) -> np.ndarray:
    """
    Normalize image to have specified mean and standard deviation.

    Args:
        image: Input image (H, W), values in [0, 1]
        mean: Target mean
        std: Target standard deviation

    Returns:
        Normalized image
    """
    img_mean = image.mean()
    img_std = image.std()

    if img_std < 1e-6:
        return np.full_like(image, mean)

    normalized = (image - img_mean) / img_std
    normalized = normalized * std + mean

    return np.clip(normalized, 0, 1)


def compute_orientation_field(
    image: np.ndarray,
    block_size: int = 16,
    smooth: bool = True
) -> np.ndarray:
    """
    Compute the local ridge orientation field.

    Args:
        image: Input grayscale image (H, W)
        block_size: Size of blocks for orientation computation
        smooth: Whether to smooth the orientation field

    Returns:
        Orientation field in radians (-pi/2 to pi/2)
    """
    # Compute gradients
    gy, gx = np.gradient(image.astype(np.float64))

    # Compute orientation using gradient tensor
    gxx = gx * gx
    gxy = gx * gy
    gyy = gy * gy

    # Block-wise averaging
    h, w = image.shape
    bh, bw = h // block_size, w // block_size
    orientation = np.zeros((bh, bw))

    for i in range(bh):
        for j in range(bw):
            y1, y2 = i * block_size, (i + 1) * block_size
            x1, x2 = j * block_size, (j + 1) * block_size

            vx = 2 * np.sum(gxy[y1:y2, x1:x2])
            vy = np.sum(gxx[y1:y2, x1:x2] - gyy[y1:y2, x1:x2])

            orientation[i, j] = 0.5 * np.arctan2(vx, vy)

    if smooth:
        # Smooth orientation field using vector averaging
        cos_2theta = np.cos(2 * orientation)
        sin_2theta = np.sin(2 * orientation)

        cos_smooth = ndimage.gaussian_filter(cos_2theta, sigma=1)
        sin_smooth = ndimage.gaussian_filter(sin_2theta, sigma=1)

        orientation = 0.5 * np.arctan2(sin_smooth, cos_smooth)

    return orientation


def compute_ridge_frequency(
    image: np.ndarray,
    orientation: np.ndarray,
    block_size: int = 16,
    window_size: int = 32
) -> np.ndarray:
    """
    Compute the local ridge frequency.

    Args:
        image: Input grayscale image (H, W)
        orientation: Orientation field
        block_size: Block size for frequency computation
        window_size: Window size for projection

    Returns:
        Ridge frequency map
    """
    h, w = image.shape
    bh, bw = orientation.shape
    frequency = np.zeros((bh, bw))

    for i in range(bh):
        for j in range(bw):
            # Get block center
            cy = i * block_size + block_size // 2
            cx = j * block_size + block_size // 2

            # Ensure window is within bounds
            if (cy - window_size // 2 < 0 or cy + window_size // 2 >= h or
                cx - window_size // 2 < 0 or cx + window_size // 2 >= w):
                continue

            # Extract window
            y1, y2 = cy - window_size // 2, cy + window_size // 2
            x1, x2 = cx - window_size // 2, cx + window_size // 2
            window = image[y1:y2, x1:x2]

            # Project along orientation
            theta = orientation[i, j]
            projection = np.sum(window, axis=1)  # Simplified projection

            # Find peaks in projection to estimate frequency
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(projection, distance=3)

            if len(peaks) >= 2:
                avg_distance = np.mean(np.diff(peaks))
                frequency[i, j] = 1.0 / avg_distance if avg_distance > 0 else 0
            else:
                frequency[i, j] = 1.0 / 9.0  # Default frequency

    return frequency


def gabor_enhance(
    image: np.ndarray,
    orientation: np.ndarray,
    frequency: np.ndarray,
    block_size: int = 16,
    ksize: int = 16
) -> np.ndarray:
    """
    Enhance fingerprint using oriented Gabor filters.

    Args:
        image: Input grayscale image (H, W)
        orientation: Orientation field
        frequency: Ridge frequency map
        block_size: Block size for enhancement
        ksize: Gabor kernel size

    Returns:
        Enhanced fingerprint image
    """
    import cv2

    h, w = image.shape
    bh, bw = orientation.shape
    enhanced = np.zeros_like(image)

    for i in range(bh):
        for j in range(bw):
            # Block boundaries
            y1 = i * block_size
            y2 = min((i + 1) * block_size, h)
            x1 = j * block_size
            x2 = min((j + 1) * block_size, w)

            # Get local orientation and frequency
            theta = orientation[i, j]
            freq = frequency[i, j]

            if freq <= 0:
                freq = 1.0 / 9.0  # Default

            # Create Gabor kernel
            sigma = 4.0
            gamma = 1.0
            lambd = 1.0 / freq

            kernel = cv2.getGaborKernel(
                (ksize, ksize),
                sigma,
                np.pi / 2 - theta,  # Perpendicular to ridges
                lambd,
                gamma,
                psi=0,
                ktype=cv2.CV_32F
            )

            # Apply Gabor filter to block
            block = image[y1:y2, x1:x2]
            filtered = cv2.filter2D(block, cv2.CV_32F, kernel)
            enhanced[y1:y2, x1:x2] = filtered

    # Normalize
    enhanced = (enhanced - enhanced.min()) / (enhanced.max() - enhanced.min() + 1e-6)

    return enhanced


def enhance_fingerprint(
    image: np.ndarray,
    normalize: bool = True,
    enhance: bool = True,
    block_size: int = 16
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Full fingerprint enhancement pipeline.

    Args:
        image: Input grayscale image (H, W), values in [0, 1]
        normalize: Whether to normalize the image
        enhance: Whether to apply Gabor enhancement
        block_size: Block size for processing

    Returns:
        Tuple of (enhanced_image, orientation_field, frequency_map)
    """
    # Normalize
    if normalize:
        image = normalize_image(image)

    # Compute orientation field
    orientation = compute_orientation_field(image, block_size)

    # Compute ridge frequency
    frequency = compute_ridge_frequency(image, orientation, block_size)

    # Gabor enhancement
    if enhance:
        enhanced = gabor_enhance(image, orientation, frequency, block_size)
    else:
        enhanced = image

    return enhanced, orientation, frequency


def binarize_fingerprint(
    image: np.ndarray,
    method: str = 'adaptive'
) -> np.ndarray:
    """
    Binarize fingerprint image.

    Args:
        image: Input grayscale image (H, W)
        method: Binarization method ('otsu', 'adaptive', 'local')

    Returns:
        Binary image (0 or 1)
    """
    import cv2

    # Convert to uint8
    img_uint8 = (image * 255).astype(np.uint8)

    if method == 'otsu':
        _, binary = cv2.threshold(img_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == 'adaptive':
        binary = cv2.adaptiveThreshold(
            img_uint8, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=2
        )
    else:  # local
        binary = cv2.adaptiveThreshold(
            img_uint8, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            blockSize=25,
            C=2
        )

    return binary.astype(np.float32) / 255.0


def thin_fingerprint(image: np.ndarray) -> np.ndarray:
    """
    Apply morphological thinning to binarized fingerprint.

    Args:
        image: Binary fingerprint image

    Returns:
        Thinned fingerprint image
    """
    from skimage.morphology import skeletonize

    binary = (image > 0.5).astype(np.uint8)
    skeleton = skeletonize(binary)

    return skeleton.astype(np.float32)
