"""Deterministic study figures for per-image fidelity and cohort summaries."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from .data import ImageRecord


def select_visual_records(
    records: Sequence[ImageRecord],
    sample_count: int,
    seed: int,
) -> List[ImageRecord]:
    """Select a reproducible sample with one image per DR grade when possible."""
    if sample_count <= 0 or not records:
        return []
    rng = np.random.default_rng(seed)
    by_grade: Dict[Optional[int], List[ImageRecord]] = {}
    for record in records:
        by_grade.setdefault(record.dr_grade, []).append(record)
    chosen: List[ImageRecord] = []
    for grade in sorted(by_grade, key=lambda value: (value is None, value if value is not None else -1)):
        members = by_grade[grade]
        chosen.append(members[int(rng.integers(0, len(members)))])
        if len(chosen) >= sample_count:
            return chosen[:sample_count]
    remaining = [record for record in records if record not in chosen]
    if remaining and len(chosen) < sample_count:
        order = rng.permutation(len(remaining))[: sample_count - len(chosen)]
        chosen.extend(remaining[index] for index in order)
    return chosen


def _safe_name(value: str) -> str:
    """Convert a filename to a compact, filesystem-safe stem."""
    stem = Path(value).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:80] or "image"


def _metric_title(metrics: Mapping[str, object]) -> str:
    """Format the requested PSNR and SSIM values for a figure title."""
    psnr = metrics.get("psnr")
    ssim = metrics.get("ssim")
    psnr_text = f"{float(psnr):.1f}" if isinstance(psnr, (int, float)) and math.isfinite(float(psnr)) else "NA"
    ssim_text = f"{float(ssim):.3f}" if isinstance(ssim, (int, float)) and math.isfinite(float(ssim)) else "NA"
    return f"PSNR {psnr_text} dB | SSIM {ssim_text}"


def _crop_bounds(
    center: Tuple[int, int],
    image_shape: Tuple[int, int],
    crop_size: int,
) -> Tuple[int, int, int, int]:
    """Return clipped square crop bounds around a row/column center."""
    height, width = image_shape
    half = crop_size // 2
    center_row, center_column = center
    top = max(0, min(height - crop_size, center_row - half))
    left = max(0, min(width - crop_size, center_column - half))
    return top, min(height, top + crop_size), left, min(width, left + crop_size)


def _optic_disc_center(rgb: np.ndarray, fov_mask: np.ndarray) -> Tuple[int, int]:
    """Estimate the brightest green-channel neighborhood inside the FOV."""
    green = rgb[:, :, 1].astype(np.float32)
    window = max(5, min(61, min(green.shape) // 8))
    local_mean = ndimage.uniform_filter(green, size=window, mode="reflect")
    local_mean[~fov_mask] = -np.inf
    row, column = np.unravel_index(int(np.argmax(local_mean)), local_mean.shape)
    return int(row), int(column)


def _fine_vessel_center(
    rgb: np.ndarray,
    fov_mask: np.ndarray,
    optic_center: Tuple[int, int],
) -> Tuple[int, int]:
    """Estimate a fine-structure crop from local green-channel variance."""
    green = rgb[:, :, 1].astype(np.float32)
    window = max(5, min(31, min(green.shape) // 20))
    mean = ndimage.uniform_filter(green, size=window, mode="reflect")
    mean_square = ndimage.uniform_filter(green * green, size=window, mode="reflect")
    local_variance = np.maximum(mean_square - mean * mean, 0.0)
    rows, columns = np.ogrid[:green.shape[0], :green.shape[1]]
    exclusion_radius = min(green.shape) // 8
    distance = (rows - optic_center[0]) ** 2 + (columns - optic_center[1]) ** 2
    candidates = fov_mask & (distance > exclusion_radius**2)
    local_variance[~candidates] = -np.inf
    if not np.isfinite(local_variance).any():
        return optic_center
    row, column = np.unravel_index(int(np.argmax(local_variance)), local_variance.shape)
    return int(row), int(column)


def _preferred_variants(
    variant_images: Mapping[str, np.ndarray],
) -> List[str]:
    """Choose representative variants for the overview grid."""
    selected: List[str] = []
    for method in ("uniform_rgb", "uniform_green", "kmeans_rgb"):
        levels_available = sorted(
            [int(key.rsplit(":", 1)[1]) for key in variant_images if key.startswith(f"{method}:")],
            reverse=True,
        )
        preferred = [16, 8, 4, 2] if method != "kmeans_rgb" else [16, 8, 4]
        for level in preferred:
            key = f"{method}:{level}"
            if key in variant_images and level in levels_available:
                selected.append(key)
    for method in ("uniform_rgb_clahe", "uniform_green_clahe", "kmeans_rgb_clahe"):
        for level in (16, 8, 4):
            key = f"{method}:{level}"
            if key in variant_images:
                selected.append(key)
    if not selected:
        selected = list(variant_images)[:15]
    return selected


def save_per_image_figures(
    output_dir: Path,
    record: ImageRecord,
    original: np.ndarray,
    fov_mask: np.ndarray,
    variant_images: Mapping[str, np.ndarray],
    variant_metrics: Mapping[str, Mapping[str, object]],
    levels: Sequence[int],
) -> None:
    """Write overview, zoom, difference, and green-histogram figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(record.image_name)
    selected = _preferred_variants(variant_images)
    panels: List[Tuple[str, np.ndarray, Mapping[str, object]]] = [
        ("original: 256 levels", original, {"psnr": float("inf"), "ssim": 1.0})
    ]
    for key in selected:
        method, level_text = key.rsplit(":", 1)
        panel_title = f"{method} | {level_text} levels"
        panels.append((panel_title, variant_images[key], variant_metrics.get(key, {})))

    columns = min(4, max(1, len(panels)))
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.8 * rows), squeeze=False)
    for index, (title, image, metrics) in enumerate(panels):
        axis = axes[index // columns][index % columns]
        axis.imshow(image)
        axis.set_title(f"{title}\n{_metric_title(metrics)}", fontsize=8)
        axis.axis("off")
    for index in range(len(panels), rows * columns):
        axes[index // columns][index % columns].axis("off")
    figure.suptitle(f"{record.image_name} | DR grade {record.dr_grade}", fontsize=11)
    figure.tight_layout()
    figure.savefig(output_dir / f"image_grid_{stem}.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    optic_center = _optic_disc_center(original, fov_mask)
    fine_center = _fine_vessel_center(original, fov_mask, optic_center)
    crop_size = max(32, min(original.shape[:2]) // 5)
    crops = (
        ("optic_disc", optic_center),
        ("fine_vessel", fine_center),
    )
    crop_levels = [level for level in levels if level in (256, 128, 64, 32, 16, 8, 4, 2)]
    for region_name, center in crops:
        top, bottom, left, right = _crop_bounds(center, original.shape[:2], crop_size)
        figure, axes = plt.subplots(1, len(crop_levels) + 1, figsize=(3.2 * (len(crop_levels) + 1), 3.5))
        images = [(256, original)] + [
            (level, variant_images[f"uniform_rgb:{level}"])
            for level in crop_levels
            if level != 256 and f"uniform_rgb:{level}" in variant_images
        ]
        for axis, (level, image) in zip(np.ravel(axes), images):
            axis.imshow(image[top:bottom, left:right])
            axis.set_title(f"{level} levels")
            axis.axis("off")
        for axis in np.ravel(axes)[len(images):]:
            axis.axis("off")
        figure.suptitle(f"{record.image_name} | {region_name} crop", fontsize=10)
        figure.tight_layout()
        figure.savefig(output_dir / f"zoom_{region_name}_{stem}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)

    difference_levels = [level for level in (16, 8, 4) if f"uniform_rgb:{level}" in variant_images]
    if difference_levels:
        figure, axes = plt.subplots(1, len(difference_levels), figsize=(4 * len(difference_levels), 4), squeeze=False)
        for axis, level in zip(axes.ravel(), difference_levels):
            difference = np.abs(original.astype(np.float32) - variant_images[f"uniform_rgb:{level}"].astype(np.float32)).mean(axis=2)
            difference[~fov_mask] = 0.0
            axis.imshow(difference, cmap="magma", vmin=0, vmax=64)
            axis.set_title(f"{level}-level RGB difference")
            axis.axis("off")
        figure.suptitle(f"FOV-restricted difference maps | {record.image_name}", fontsize=10)
        figure.tight_layout()
        figure.savefig(output_dir / f"difference_maps_{stem}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)

    histogram_levels = [level for level in (16, 8, 4) if f"uniform_rgb:{level}" in variant_images]
    if histogram_levels:
        figure, axes = plt.subplots(1, len(histogram_levels), figsize=(4.5 * len(histogram_levels), 3.5), squeeze=False)
        original_green = original[:, :, 1][fov_mask]
        for axis, level in zip(axes.ravel(), histogram_levels):
            quantized_green = variant_images[f"uniform_rgb:{level}"][:, :, 1][fov_mask]
            axis.hist(original_green, bins=64, range=(0, 256), density=True, histtype="step", label="original")
            axis.hist(quantized_green, bins=64, range=(0, 256), density=True, histtype="step", label=f"{level} levels")
            axis.set_title(f"Green channel | {level} levels")
            axis.set_xlabel("Intensity")
            axis.set_ylabel("Density")
            axis.legend(fontsize=8)
        figure.suptitle(f"FOV-restricted green-channel histograms | {record.image_name}", fontsize=10)
        figure.tight_layout()
        figure.savefig(output_dir / f"green_histogram_{stem}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)


def save_average_metric_plots(output_dir: Path, summary_rows: Sequence[Mapping[str, object]]) -> None:
    """Plot means and standard-deviation error bars for requested metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_metrics = (
        ("psnr", "PSNR (dB)"),
        ("ssim", "Mask-aware SSIM"),
        ("seg_agreement_dice", "Segmentation agreement Dice"),
        ("graph_nodes", "Graph nodes"),
        ("graph_edges", "Graph edges"),
        ("encoder_cosine", "Encoder embedding cosine"),
        ("storage_kb", "Theoretical storage (KB)"),
        ("png_size_kb", "Actual PNG size (KB)"),
    )
    figure, axes = plt.subplots(2, 4, figsize=(17, 8))
    for axis, (metric, title) in zip(axes.ravel(), panel_metrics):
        plotted = False
        methods = sorted(
            {
                str(row["method"])
                for row in summary_rows
                if row.get("scope") == "overall" and row.get("metric") == metric
            }
        )
        for method in methods:
            points = [
                row for row in summary_rows
                if row.get("scope") == "overall"
                and row.get("method") == method
                and row.get("metric") == metric
                and str(row.get("levels", "")).isdigit()
                and row.get("mean") not in (None, "")
            ]
            points.sort(key=lambda row: int(row["levels"]), reverse=True)
            if not points:
                continue
            x_values = [int(row["levels"]) for row in points]
            means = [float(row["mean"]) for row in points]
            deviations = [float(row["std"]) if row.get("std") not in (None, "") else 0.0 for row in points]
            axis.errorbar(x_values, means, yerr=deviations, marker="o", capsize=2, label=method)
            plotted = True
        axis.set_title(title)
        axis.set_xlabel("Levels")
        axis.grid(True, alpha=0.25)
        if plotted:
            axis.invert_xaxis()
            axis.legend(fontsize=6)
        else:
            axis.text(0.5, 0.5, "Unavailable: optional phase was skipped" if metric in {"seg_agreement_dice", "graph_nodes", "graph_edges", "encoder_cosine"} else "No finite values", ha="center", va="center", transform=axis.transAxes, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "average_metrics_vs_levels.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_grade_metric_plots(output_dir: Path, summary_rows: Sequence[Mapping[str, object]]) -> None:
    """Plot agreement and embedding similarity by grade with one line per grade."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = (
        ("seg_agreement_dice", "Segmentation agreement Dice by DR grade"),
        ("gnn_cosine", "GNN embedding cosine by DR grade"),
        ("encoder_cosine", "Retinal encoder cosine by DR grade"),
    )
    grades = sorted(
        {int(row["dr_grade"]) for row in summary_rows if row.get("scope") == "grade" and row.get("dr_grade") not in (None, "")}
    )
    for metric, title in metrics:
        figure, axis = plt.subplots(figsize=(8, 5))
        plotted = False
        methods = sorted(
            {
                str(row["method"])
                for row in summary_rows
                if row.get("scope") == "grade" and row.get("metric") == metric
            }
        )
        for method in methods:
            for grade in grades:
                points = [
                    row for row in summary_rows
                    if row.get("scope") == "grade"
                    and row.get("dr_grade") == str(grade)
                    and row.get("method") == method
                    and row.get("metric") == metric
                    and row.get("mean") not in (None, "")
                    and str(row.get("levels", "")).isdigit()
                ]
                points.sort(key=lambda row: int(row["levels"]), reverse=True)
                if points:
                    axis.plot(
                        [int(row["levels"]) for row in points],
                        [float(row["mean"]) for row in points],
                        marker="o",
                        label=f"grade {grade} | {method}",
                    )
                    plotted = True
        axis.set_title(title)
        axis.set_xlabel("Levels")
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.25)
        if plotted:
            axis.invert_xaxis()
            axis.legend(fontsize=7)
        else:
            axis.text(0.5, 0.5, "Unavailable: required model code/checkpoint not loaded", ha="center", va="center", transform=axis.transAxes)
        figure.tight_layout()
        figure.savefig(output_dir / f"grade_{metric}_vs_levels.png", dpi=150, bbox_inches="tight")
        plt.close(figure)


def save_minimum_level_table(output_dir: Path, acceptance_rows: Sequence[Mapping[str, object]]) -> None:
    """Render the minimum-acceptable-level report as a readable table figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    display_rows = [
        [
            str(row.get("phase", "")),
            str(row.get("scope", "")) + (f" {row.get('dr_grade')}" if row.get("dr_grade") not in (None, "") else ""),
            str(row.get("method", "")),
            str(row.get("minimum_levels", "") or "NA"),
            str(row.get("status", "")),
        ]
        for row in acceptance_rows
    ]
    figure_height = max(3.0, 0.28 * len(display_rows) + 1.2)
    figure, axis = plt.subplots(figsize=(13, figure_height))
    axis.axis("off")
    table = axis.table(
        cellText=display_rows,
        colLabels=["Phase", "Scope", "Method", "Minimum levels", "Status"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.25)
    axis.set_title("Minimum acceptable levels by phase and DR grade", pad=14)
    figure.tight_layout()
    figure.savefig(output_dir / "minimum_acceptable_levels.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
