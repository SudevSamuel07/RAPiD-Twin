"""Proxy downstream measurements used when RAPiD-Twin inference is unavailable."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from .data import ImageRecord


LOGGER = logging.getLogger("quantization_study")


def _otsu_threshold(values: np.ndarray) -> float:
    """Return Otsu's threshold for finite values in a non-empty vector."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("inf")
    histogram, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    probabilities = histogram.astype(np.float64) / max(float(histogram.sum()), 1.0)
    centers = (edges[:-1] + edges[1:]) / 2.0
    cumulative = np.cumsum(probabilities)
    means = np.cumsum(probabilities * centers)
    total_mean = means[-1]
    denominator = cumulative * (1.0 - cumulative)
    between = np.zeros_like(denominator)
    valid = denominator > 0
    between[valid] = (total_mean * cumulative[valid] - means[valid]) ** 2 / denominator[valid]
    return float(centers[int(np.argmax(between))])


def frangi_vessel_mask(green: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
    """Apply a multi-scale Frangi vesselness filter and Otsu threshold in the FOV."""
    if green.ndim != 2 or fov_mask.shape != green.shape:
        raise ValueError("Frangi input must be a 2D green channel and a matching FOV mask.")
    if not fov_mask.any():
        return np.zeros(green.shape, dtype=bool)

    original_shape = green.shape
    original_fov_mask = fov_mask
    max_dimension = max(green.shape)
    if max_dimension > 384:
        scale = 384.0 / max_dimension
        resized_shape = (max(1, round(green.shape[0] * scale)), max(1, round(green.shape[1] * scale)))
        resized_green = Image.fromarray(green).resize(
            (resized_shape[1], resized_shape[0]), resample=Image.Resampling.BILINEAR
        )
        resized_mask = Image.fromarray(fov_mask.astype(np.uint8) * 255).resize(
            (resized_shape[1], resized_shape[0]), resample=Image.Resampling.NEAREST
        )
        green = np.asarray(resized_green, dtype=np.uint8)
        fov_mask = np.asarray(resized_mask, dtype=np.uint8) > 0

    image = green.astype(np.float64) / 255.0
    image = 1.0 - image
    vesselness = np.zeros(green.shape, dtype=np.float64)
    alpha = 0.5
    beta = 0.5
    for scale in (1.0, 2.0, 3.0):
        hessian_xx = ndimage.gaussian_filter(image, scale, order=(0, 2)) * scale**2
        hessian_yy = ndimage.gaussian_filter(image, scale, order=(2, 0)) * scale**2
        hessian_xy = ndimage.gaussian_filter(image, scale, order=(1, 1)) * scale**2
        trace = hessian_xx + hessian_yy
        discriminant = np.sqrt(np.maximum((hessian_xx - hessian_yy) ** 2 + 4.0 * hessian_xy**2, 0.0))
        eigen_small = (trace - discriminant) / 2.0
        eigen_large = (trace + discriminant) / 2.0
        swap = np.abs(eigen_small) > np.abs(eigen_large)
        lambda_1 = np.where(swap, eigen_large, eigen_small)
        lambda_2 = np.where(swap, eigen_small, eigen_large)
        ratio = np.abs(lambda_1) / np.maximum(np.abs(lambda_2), 1e-12)
        strength = np.sqrt(lambda_1**2 + lambda_2**2)
        response = (
            (1.0 - np.exp(-(ratio**2) / (2.0 * alpha**2)))
            * np.exp(-(strength**2) / (2.0 * beta**2))
        )
        response[lambda_2 >= 0.0] = 0.0
        vesselness = np.maximum(vesselness, response)

    vesselness[~fov_mask] = 0.0
    threshold = _otsu_threshold(vesselness[fov_mask])
    result = (vesselness > threshold) & fov_mask
    if result.shape != original_shape:
        result_image = Image.fromarray(result.astype(np.uint8) * 255).resize(
            (original_shape[1], original_shape[0]), resample=Image.Resampling.NEAREST
        )
        result = np.asarray(result_image, dtype=np.uint8) > 0
    return result & original_fov_mask


def _overlap_metrics(first: np.ndarray, second: np.ndarray) -> Tuple[float, float]:
    """Return Dice and IoU, defining two empty masks as perfect agreement."""
    intersection = int(np.logical_and(first, second).sum())
    combined = int(first.sum() + second.sum())
    union = int(np.logical_or(first, second).sum())
    dice = 1.0 if combined == 0 else 2.0 * intersection / combined
    iou = 1.0 if union == 0 else intersection / union
    return float(dice), float(iou)


def _ground_truth_mask(record: ImageRecord, shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """Load and nearest-neighbor resize a matched ground-truth vessel mask."""
    if record.mask_path is None:
        return None
    try:
        with Image.open(record.mask_path) as image:
            mask = image.convert("L").resize((shape[1], shape[0]), Image.Resampling.NEAREST)
            return np.asarray(mask, dtype=np.uint8) > 0
    except (OSError, ValueError) as error:
        LOGGER.warning("Could not read vessel mask %s: %s", record.mask_path, error)
        return None


def segmentation_metrics(
    original_green: np.ndarray,
    quantized_green: np.ndarray,
    fov_mask: np.ndarray,
    record: ImageRecord,
    baseline_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compare Frangi/Otsu segmentations and optionally measure ground-truth overlap."""
    if not fov_mask.any():
        return {
            "seg_agreement_dice": float("nan"),
            "seg_agreement_iou": float("nan"),
            "seg_dice_gt": float("nan"),
            "seg_iou_gt": float("nan"),
        }
    baseline = baseline_mask if baseline_mask is not None else frangi_vessel_mask(original_green, fov_mask)
    candidate = frangi_vessel_mask(quantized_green, fov_mask)
    agreement_dice, agreement_iou = _overlap_metrics(baseline, candidate)
    result = {
        "seg_agreement_dice": agreement_dice,
        "seg_agreement_iou": agreement_iou,
    }
    truth = _ground_truth_mask(record, fov_mask.shape)
    if truth is not None:
        truth &= fov_mask
        dice, iou = _overlap_metrics(truth, candidate)
        result.update({"seg_dice_gt": dice, "seg_iou_gt": iou})
    return result


class ResNet50Features:
    """ImageNet-pretrained ResNet-50 with its global-average-pooled feature output."""

    def __init__(self) -> None:
        try:
            import torch
            from torchvision.models import ResNet50_Weights, resnet50
        except (AttributeError, ImportError, RuntimeError, OSError) as error:
            raise RuntimeError(
                "Embedding proxy could not import torch/torchvision. Install compatible "
                "versions of both packages and verify torchvision's compiled operators."
            ) from error

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model = resnet50(weights=ResNet50_Weights.DEFAULT)
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError) as error:
            raise RuntimeError(
                "Could not load pretrained ImageNet ResNet-50 weights. Check torchvision "
                "installation and pretrained-weight availability."
            ) from error
        model.fc = torch.nn.Identity()
        model.eval().to(self.device)
        self.model = model
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)

    def extract(self, rgb: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
        """Return pooled 2048-D features after excluding pixels outside the FOV."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or fov_mask.shape != rgb.shape[:2]:
            raise ValueError("ResNet input must be RGB with a matching 2D FOV mask.")
        torch = self.torch
        masked_rgb = np.where(fov_mask[:, :, None], rgb, 0).astype(np.uint8)
        tensor = torch.from_numpy(np.ascontiguousarray(masked_rgb)).to(self.device)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        tensor = torch.nn.functional.interpolate(
            tensor, size=(224, 224), mode="bilinear", align_corners=False
        )
        resized_mask = torch.from_numpy(fov_mask.astype(np.uint8)).to(self.device)
        resized_mask = torch.nn.functional.interpolate(
            resized_mask[None, None].float(), size=(224, 224), mode="nearest"
        ).bool()
        tensor = (tensor - self.mean) / self.std
        tensor = torch.where(resized_mask, tensor, torch.zeros_like(tensor))
        with torch.inference_mode():
            return self.model(tensor).squeeze(0).detach().cpu().numpy().astype(np.float64)


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Return cosine similarity, with NaN for zero-norm feature vectors."""
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.dot(first, second) / denominator) if denominator > 0 else float("nan")


def train_grade_classifier(
    records: Sequence[ImageRecord],
    baseline_features: Mapping[str, np.ndarray],
    seed: int,
) -> Tuple[object, List[ImageRecord]]:
    """Train a fixed-seed logistic classifier and return its stratified validation set."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
    except ImportError as error:
        raise RuntimeError("The classifier proxy requires scikit-learn.") from error

    labeled = [
        record for record in records
        if record.dr_grade is not None and (record.image_id or record.image_name) in baseline_features
    ]
    grade_counts: Dict[int, int] = {}
    for record in labeled:
        grade_counts[record.dr_grade] = grade_counts.get(record.dr_grade, 0) + 1
    eligible = [record for record in labeled if grade_counts[record.dr_grade] >= 2]
    if len(eligible) != len(labeled):
        LOGGER.warning("Classifier excluded grades with fewer than two labeled images.")
    if len(eligible) < 4:
        raise RuntimeError("Classifier proxy needs at least four labeled images with repeated grades.")
    indices = np.arange(len(eligible))
    labels = np.asarray([record.dr_grade for record in eligible], dtype=np.int64)
    train_indices, validation_indices = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=labels
    )
    train_records = [eligible[int(index)] for index in train_indices]
    validation_records = [eligible[int(index)] for index in validation_indices]
    train_features = np.stack([baseline_features[record.image_id or record.image_name] for record in train_records])
    train_labels = np.asarray([record.dr_grade for record in train_records], dtype=np.int64)
    classifier = LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    classifier.fit(train_features, train_labels)
    return classifier, validation_records


def classifier_metrics(
    classifier: object,
    validation_records: Sequence[ImageRecord],
    features: Mapping[str, np.ndarray],
) -> Dict[str, float]:
    """Return accuracy and quadratic weighted kappa on fixed validation images."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score

    observed = [
        record for record in validation_records
        if (record.image_id or record.image_name) in features
    ]
    if not observed:
        return {"classifier_accuracy": float("nan"), "classifier_kappa": float("nan")}
    truth = np.asarray([record.dr_grade for record in observed], dtype=np.int64)
    matrix = np.stack([features[record.image_id or record.image_name] for record in observed])
    predicted = classifier.predict(matrix)
    kappa = cohen_kappa_score(truth, predicted, weights="quadratic")
    return {
        "classifier_accuracy": float(accuracy_score(truth, predicted)),
        "classifier_kappa": float(kappa) if math.isfinite(float(kappa)) else float("nan"),
    }


def find_rapid_twin_checkpoints(repository_root: Path) -> Dict[str, Optional[Path]]:
    """Find known RAPiD-Twin checkpoints in documented checkpoint directories."""
    directories = (
        repository_root / "Digital Twin" / "checkpoint",
        repository_root / "checkpoints",
        repository_root / "Digital twin" / "checkpoint",
    )
    names = {
        "segmentation": ("best_seg_model.pt", "swa_finetune_sota.pt"),
        "retinal_encoder": ("retinal_encoder_best.pt",),
    }
    found: Dict[str, Optional[Path]] = {}
    for key, candidates in names.items():
        found[key] = next(
            (directory / name for directory in directories for name in candidates if (directory / name).is_file()),
            None,
        )
    return found
