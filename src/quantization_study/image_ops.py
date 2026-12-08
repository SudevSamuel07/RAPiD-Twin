"""Image loading, field-of-view detection, quantization, and fidelity metrics."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class ImageQuality:
    """Image quality flags derived from the source image and its FOV."""

    low_quality: bool
    reasons: Tuple[str, ...]
    mean_intensity: float
    laplacian_variance: float


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as an 8-bit RGB array, with a path-specific error."""
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as error:
        raise ValueError(f"Could not read image {path}: {error}") from error


def _disk(radius: int) -> np.ndarray:
    """Create a boolean disk structuring element for FOV morphology."""
    coordinates = np.arange(-radius, radius + 1)
    rows, columns = np.meshgrid(coordinates, coordinates, indexing="ij")
    return rows * rows + columns * columns <= radius * radius


def field_of_view_mask(rgb: np.ndarray, threshold: int = 5) -> np.ndarray:
    """Estimate the retinal FOV using thresholding, closing, and hole filling."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image shaped (H, W, 3), got {rgb.shape}")
    intensity = np.max(rgb, axis=2)
    foreground = intensity > threshold
    if not foreground.any():
        return np.zeros(foreground.shape, dtype=bool)

    radius = max(1, min(15, min(rgb.shape[:2]) // 100))
    closed = ndimage.binary_closing(foreground, structure=_disk(radius))
    filled = ndimage.binary_fill_holes(closed)
    components, component_count = ndimage.label(filled)
    if component_count == 0:
        return np.zeros(foreground.shape, dtype=bool)
    component_sizes = np.bincount(components.ravel())
    component_sizes[0] = 0
    return components == int(component_sizes.argmax())


def assess_quality(
    rgb: np.ndarray,
    fov_mask: np.ndarray,
    dark_threshold: float = 15.0,
    blur_threshold: float = 5.0,
) -> ImageQuality:
    """Flag very dark, blurred, or empty-FOV images without rejecting them."""
    reasons = []
    if not fov_mask.any():
        return ImageQuality(True, ("empty_fov",), float("nan"), float("nan"))

    gray = rgb.astype(np.float32).mean(axis=2)
    mean_intensity = float(gray[fov_mask].mean())
    laplacian_variance = float(ndimage.laplace(gray)[fov_mask].var())
    if mean_intensity < dark_threshold:
        reasons.append("very_dark")
    if laplacian_variance < blur_threshold:
        reasons.append("blurred")
    return ImageQuality(
        low_quality=bool(reasons),
        reasons=tuple(reasons),
        mean_intensity=mean_intensity,
        laplacian_variance=laplacian_variance,
    )


def quantize_uniform_rgb(rgb: np.ndarray, levels: int) -> np.ndarray:
    """Uniformly quantize and reconstruct each RGB channel independently."""
    _validate_levels(levels)
    values = rgb.astype(np.float32)
    indices = np.rint(values * ((levels - 1) / 255.0))
    reconstructed = np.rint(indices * (255.0 / (levels - 1)))
    return np.clip(reconstructed, 0, 255).astype(np.uint8)


def quantize_green(rgb: np.ndarray, levels: int) -> np.ndarray:
    """Uniformly quantize only green while preserving red and blue unchanged."""
    result = rgb.copy()
    result[:, :, 1] = quantize_uniform_rgb(rgb[:, :, 1:2].repeat(3, axis=2), levels)[:, :, 1]
    return result


def quantize_kmeans(
    rgb: np.ndarray,
    fov_mask: np.ndarray,
    clusters: int,
    random_state: int,
    fit_sample_size: int = 20000,
) -> np.ndarray:
    """Fit a fixed-seed colour codebook on FOV pixels and quantize the image."""
    if clusters < 2:
        raise ValueError("K-means colour cluster count must be at least 2")
    if not fov_mask.any():
        return rgb.copy()
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as error:
        raise RuntimeError(
            "K-means quantization requires scikit-learn; install it with "
            "'python -m pip install scikit-learn'."
        ) from error

    pixels = rgb[fov_mask].astype(np.float32)
    unique_count = np.unique(pixels, axis=0).shape[0]
    effective_clusters = min(clusters, unique_count)
    if effective_clusters < 2:
        return rgb.copy()
    rng = np.random.default_rng(random_state)
    if pixels.shape[0] > fit_sample_size:
        sample_indices = rng.choice(pixels.shape[0], fit_sample_size, replace=False)
        fit_pixels = pixels[sample_indices]
    else:
        fit_pixels = pixels

    estimator = MiniBatchKMeans(
        n_clusters=effective_clusters,
        random_state=random_state,
        n_init=3,
        batch_size=max(256, min(4096, effective_clusters * 8)),
        max_iter=100,
    )
    estimator.fit(fit_pixels)
    result = rgb.copy()
    flat_pixels = rgb.reshape(-1, 3).astype(np.float32)
    fov_indices = np.flatnonzero(fov_mask.ravel())
    for start in range(0, fov_indices.size, 65536):
        index_batch = fov_indices[start : start + 65536]
        labels = estimator.predict(flat_pixels[index_batch])
        flat_pixels[index_batch] = estimator.cluster_centers_[labels]
    result = np.clip(np.rint(flat_pixels.reshape(rgb.shape)), 0, 255).astype(np.uint8)
    return result


def apply_clahe_green(
    rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """Apply CLAHE to green-channel intensities before a quantization condition."""
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "The --clahe option requires OpenCV; install it with "
            "'python -m pip install opencv-python-headless'."
        ) from error

    result = rgb.copy()
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    result[:, :, 1] = clahe.apply(result[:, :, 1])
    return result


def _validate_levels(levels: int) -> None:
    """Validate a uniform quantization level count."""
    if levels < 2 or levels > 256:
        raise ValueError(f"Quantization levels must be between 2 and 256, got {levels}")


def _masked_ssim(
    original: np.ndarray,
    quantized: np.ndarray,
    fov_mask: np.ndarray,
    window_size: int = 7,
) -> float:
    """Compute local SSIM and average only spatial locations inside the FOV."""
    if not fov_mask.any():
        return float("nan")
    first = original.astype(np.float32) / 255.0
    second = quantized.astype(np.float32) / 255.0
    if first.ndim == 2:
        first = first[:, :, None]
        second = second[:, :, None]
    size = min(window_size, min(first.shape[:2]))
    if size % 2 == 0:
        size = max(1, size - 1)
    filter_size = (size, size, 1)
    mask_values = fov_mask.astype(np.float32)[:, :, None]
    local_weight = ndimage.uniform_filter(mask_values, size=filter_size, mode="reflect")
    local_weight = np.maximum(local_weight, 1e-12)
    mean_first = ndimage.uniform_filter(first * mask_values, size=filter_size, mode="reflect") / local_weight
    mean_second = ndimage.uniform_filter(second * mask_values, size=filter_size, mode="reflect") / local_weight
    mean_first_sq = mean_first * mean_first
    mean_second_sq = mean_second * mean_second
    mean_product = mean_first * mean_second
    var_first = np.maximum(
        ndimage.uniform_filter(first * first * mask_values, size=filter_size, mode="reflect") / local_weight - mean_first_sq,
        0.0,
    )
    var_second = np.maximum(
        ndimage.uniform_filter(second * second * mask_values, size=filter_size, mode="reflect") / local_weight - mean_second_sq,
        0.0,
    )
    covariance = (
        ndimage.uniform_filter(first * second * mask_values, size=filter_size, mode="reflect") / local_weight
        - mean_product
    )
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mean_product + c1) * (2.0 * covariance + c2)
    denominator = (mean_first_sq + mean_second_sq + c1) * (var_first + var_second + c2)
    score_map = numerator / np.maximum(denominator, 1e-12)
    return float(score_map[fov_mask].mean())


def _mean_channel_entropy(rgb: np.ndarray, fov_mask: np.ndarray) -> float:
    """Return the mean Shannon entropy of the three FOV-restricted channels."""
    if not fov_mask.any():
        return float("nan")
    entropies = []
    for channel in range(3):
        counts = np.bincount(rgb[:, :, channel][fov_mask], minlength=256).astype(np.float64)
        probabilities = counts[counts > 0] / counts.sum()
        entropies.append(float(-(probabilities * np.log2(probabilities)).sum()))
    return float(np.mean(entropies))


def png_size_kb(rgb: np.ndarray) -> float:
    """Return actual encoded RGB or grayscale PNG size without writing a file."""
    stream = BytesIO()
    mode = "L" if rgb.ndim == 2 else "RGB"
    Image.fromarray(rgb, mode=mode).save(stream, format="PNG", optimize=False)
    return stream.tell() / 1024.0


def theoretical_bits_per_pixel(method: str, levels: int, pixel_count: int) -> float:
    """Estimate ideal payload bpp, including a K-means RGB codebook."""
    _validate_levels(levels)
    if method.startswith("uniform_rgb"):
        return 3.0 * math.log2(levels)
    if method.startswith("uniform_green"):
        return 16.0 + math.log2(levels)
    if method.startswith("kmeans_rgb"):
        index_bits = math.ceil(math.log2(levels))
        palette_bits = (levels * 3 * 8) / max(pixel_count, 1)
        return float(index_bits + palette_bits)
    return 24.0


def image_fidelity_metrics(
    original: np.ndarray,
    quantized: np.ndarray,
    fov_mask: np.ndarray,
    bits_per_pixel: float,
) -> Dict[str, float]:
    """Compute mask-aware fidelity, entropy, and storage measurements."""
    pixel_count = int(fov_mask.sum())
    if pixel_count == 0:
        return {
            "mse": float("nan"),
            "psnr": float("nan"),
            "ssim": float("nan"),
            "green_only_mse": float("nan"),
            "green_only_psnr": float("nan"),
            "green_only_ssim": float("nan"),
            "rgb_green_channel_mse": float("nan"),
            "rgb_green_channel_psnr": float("nan"),
            "rgb_green_channel_ssim": float("nan"),
            "green_only_png_size_kb": png_size_kb(quantized[:, :, 1]),
            "entropy": float("nan"),
            "storage_kb": 0.0,
            "png_size_kb": png_size_kb(quantized),
        }

    delta = original.astype(np.float64)[fov_mask] - quantized.astype(np.float64)[fov_mask]
    mse = float(np.mean(delta * delta))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)
    green_original = original[:, :, 1]
    green_quantized = quantized[:, :, 1]
    green_delta = green_original.astype(np.float64)[fov_mask] - green_quantized.astype(np.float64)[fov_mask]
    green_mse = float(np.mean(green_delta * green_delta))
    green_psnr = float("inf") if green_mse == 0.0 else 10.0 * math.log10((255.0**2) / green_mse)
    green_ssim = _masked_ssim(green_original, green_quantized, fov_mask)
    storage_kb = pixel_count * bits_per_pixel / 8.0 / 1024.0
    return {
        "mse": mse,
        "psnr": psnr,
        "ssim": _masked_ssim(original, quantized, fov_mask),
        "green_only_mse": green_mse,
        "green_only_psnr": green_psnr,
        "green_only_ssim": green_ssim,
        "rgb_green_channel_mse": green_mse,
        "rgb_green_channel_psnr": green_psnr,
        "rgb_green_channel_ssim": green_ssim,
        "green_only_png_size_kb": png_size_kb(green_quantized),
        "entropy": _mean_channel_entropy(quantized, fov_mask),
        "storage_kb": storage_kb,
        "png_size_kb": png_size_kb(quantized),
    }


def relative_error(original_value: float, quantized_value: float) -> float:
    """Compute absolute relative error, returning NaN for invalid baselines."""
    if not np.isfinite(original_value) or not np.isfinite(quantized_value):
        return float("nan")
    return abs(quantized_value - original_value) / max(abs(original_value), 1e-12)
