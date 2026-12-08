"""Stable CSV schema for quantization study outputs."""

from __future__ import annotations

from typing import Dict, Mapping, Optional


METRIC_COLUMNS = (
    "image_name",
    "image_id",
    "dr_grade",
    "low_quality",
    "method",
    "levels",
    "bits_per_pixel",
    "mse",
    "psnr",
    "ssim",
    "green_only_mse",
    "green_only_psnr",
    "green_only_ssim",
    "green_only_png_size_kb",
    "rgb_green_channel_mse",
    "rgb_green_channel_psnr",
    "rgb_green_channel_ssim",
    "entropy",
    "storage_kb",
    "png_size_kb",
    "seg_agreement_dice",
    "seg_agreement_iou",
    "seg_dice_gt",
    "seg_iou_gt",
    "seg_sensitivity",
    "seg_specificity",
    "graph_nodes",
    "graph_edges",
    "vessel_length",
    "gnn_cosine",
    "encoder_cosine",
    "embedding_cosine",
    "classifier_accuracy",
    "classifier_kappa",
    "segmentation_source",
    "embedding_source",
    "classifier_source",
    "biomarker_rel_error",
)

OPTIONAL_METRICS = (
    "seg_agreement_dice",
    "seg_agreement_iou",
    "seg_dice_gt",
    "seg_iou_gt",
    "seg_sensitivity",
    "seg_specificity",
    "graph_nodes",
    "graph_edges",
    "vessel_length",
    "gnn_cosine",
    "encoder_cosine",
    "embedding_cosine",
    "classifier_accuracy",
    "classifier_kappa",
    "biomarker_rel_error",
)


def new_metric_row(
    image_name: str,
    dr_grade: Optional[int],
    low_quality: bool,
    method: str,
    levels: int,
    bits_per_pixel: float,
    metrics: Mapping[str, object],
    image_id: Optional[str] = None,
) -> Dict[str, object]:
    """Construct one row and preserve blank values for unavailable phases."""
    row: Dict[str, object] = {column: "" for column in METRIC_COLUMNS}
    row.update(
        {
            "image_name": image_name,
            "image_id": image_id or image_name,
            "dr_grade": "" if dr_grade is None else dr_grade,
            "low_quality": bool(low_quality),
            "method": method,
            "levels": levels,
            "bits_per_pixel": bits_per_pixel,
        }
    )
    for key, value in metrics.items():
        if key in row:
            row[key] = value
    return row
