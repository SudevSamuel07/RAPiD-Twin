"""Run the reproducible retinal pixel-quantization study."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

from .data import ImageRecord, load_image_records
from .image_ops import (
    apply_clahe_green,
    assess_quality,
    field_of_view_mask,
    image_fidelity_metrics,
    load_rgb,
    quantize_green,
    quantize_kmeans,
    quantize_uniform_rgb,
    theoretical_bits_per_pixel,
)
from .optional_phases import log_phase_availability
from .schema import METRIC_COLUMNS, new_metric_row
from .statistics import write_csv, write_statistics
from .visualization import (
    save_average_metric_plots,
    save_grade_metric_plots,
    save_minimum_level_table,
    save_per_image_figures,
    select_visual_records,
)


DEFAULT_LEVELS = (256, 128, 64, 32, 16, 8, 4, 2)
DEFAULT_KMEANS_LEVELS = (64, 32, 16, 8, 4)
LOGGER = logging.getLogger("quantization_study")


def _unique_levels(values: Sequence[int], name: str) -> List[int]:
    """Validate and preserve order for a configured level list."""
    levels = list(dict.fromkeys(int(value) for value in values))
    if not levels:
        raise ValueError(f"At least one value is required for {name}.")
    invalid = [value for value in levels if value < 2 or value > 256]
    if invalid:
        raise ValueError(f"{name} values must be in [2, 256], got {invalid}.")
    return levels


def _conditions(
    levels: Sequence[int],
    kmeans_levels: Sequence[int],
    use_clahe: bool,
) -> List[Tuple[str, str, int]]:
    """Build configured RGB, green-only, and K-means method conditions."""
    conditions: List[Tuple[str, str, int]] = []
    method_kinds = (
        ("uniform_rgb", "uniform_rgb"),
        ("uniform_green", "uniform_green"),
        ("kmeans_rgb", "kmeans_rgb"),
    )
    for method, kind in method_kinds:
        method_levels = kmeans_levels if kind == "kmeans_rgb" else levels
        for level in method_levels:
            conditions.append((method, kind, level))
            if use_clahe:
                conditions.append((f"{method}_clahe", kind, level))
    return conditions


def _blank_row(record: ImageRecord, method: str, level: int, low_quality: bool) -> Dict[str, object]:
    """Construct an output row for unreadable images or failed conditions."""
    return new_metric_row(
        image_name=record.image_name,
        dr_grade=record.dr_grade,
        low_quality=low_quality,
        method=method,
        levels=level,
        bits_per_pixel=float("nan"),
        metrics={},
    )


def _variant_image(
    rgb: np.ndarray,
    fov_mask: np.ndarray,
    kind: str,
    levels: int,
    random_state: int,
) -> np.ndarray:
    """Apply one configured quantization transform to an RGB image."""
    if kind == "uniform_rgb":
        return quantize_uniform_rgb(rgb, levels)
    if kind == "uniform_green":
        return quantize_green(rgb, levels)
    if kind == "kmeans_rgb":
        return quantize_kmeans(rgb, fov_mask, levels, random_state)
    raise ValueError(f"Unsupported quantization kind: {kind}")


def _json_safe(value: object) -> object:
    """Convert common NumPy and non-finite values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def run_study(args: argparse.Namespace) -> Dict[str, object]:
    """Run image quantization, fidelity analysis, optional-phase skips, and reports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    levels = _unique_levels(args.levels, "--levels")
    kmeans_levels = _unique_levels(args.kmeans_levels, "--kmeans-levels")
    conditions = _conditions(levels, kmeans_levels, args.clahe)
    records, data_metadata = load_image_records(
        data_dir=args.data_dir,
        images_dir=args.images_dir,
        labels_file=args.labels_file,
        masks_dir=args.masks_dir,
        max_images=args.max_images,
        seed=args.seed,
    )
    results_dir = args.results_dir.expanduser().resolve()
    visualization_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir.mkdir(parents=True, exist_ok=True)

    phase_status = log_phase_availability(LOGGER)
    visual_records = select_visual_records(records, args.visual_samples, args.seed)
    visual_names = {record.image_name for record in visual_records}
    metric_rows: List[Dict[str, object]] = []
    quality_counts: Dict[str, int] = {}
    unreadable_images: List[str] = []
    generated_condition_count = 0

    for image_index, record in enumerate(tqdm(records, desc="Quantizing fundus images", unit="image")):
        try:
            original = load_rgb(record.image_path)
        except ValueError as error:
            LOGGER.warning("Unreadable image %s: %s", record.image_path, error)
            unreadable_images.append(record.image_name)
            metric_rows.append(_blank_row(record, "baseline", 256, True))
            for method, _, level in conditions:
                metric_rows.append(_blank_row(record, method, level, True))
            continue

        fov_mask = field_of_view_mask(original, threshold=args.fov_threshold)
        quality = assess_quality(
            original,
            fov_mask,
            dark_threshold=args.dark_threshold,
            blur_threshold=args.blur_threshold,
        )
        for reason in quality.reasons:
            quality_counts[reason] = quality_counts.get(reason, 0) + 1

        baseline_metrics = image_fidelity_metrics(
            original,
            original,
            fov_mask,
            bits_per_pixel=24.0,
        )
        metric_rows.append(
            new_metric_row(
                image_name=record.image_name,
                dr_grade=record.dr_grade,
                low_quality=quality.low_quality,
                method="baseline",
                levels=256,
                bits_per_pixel=24.0,
                metrics=baseline_metrics,
            )
        )

        visual_images: Dict[str, np.ndarray] = {}
        visual_metrics: Dict[str, Dict[str, object]] = {}
        for condition_index, (method, kind, level) in enumerate(conditions):
            try:
                quantization_input = (
                    apply_clahe_green(original, args.clahe_clip_limit, args.clahe_tile_grid_size)
                    if method.endswith("_clahe")
                    else original
                )
                quantized = _variant_image(
                    quantization_input,
                    fov_mask,
                    kind,
                    level,
                    random_state=args.seed + image_index * 1009 + condition_index,
                )
                bits_per_pixel = theoretical_bits_per_pixel(
                    method,
                    level,
                    int(fov_mask.sum()),
                )
                fidelity = image_fidelity_metrics(
                    original,
                    quantized,
                    fov_mask,
                    bits_per_pixel=bits_per_pixel,
                )
                metric_rows.append(
                    new_metric_row(
                        image_name=record.image_name,
                        dr_grade=record.dr_grade,
                        low_quality=quality.low_quality,
                        method=method,
                        levels=level,
                        bits_per_pixel=bits_per_pixel,
                        metrics=fidelity,
                    )
                )
                generated_condition_count += 1
                if record.image_name in visual_names:
                    variant_key = f"{method}:{level}"
                    visual_images[variant_key] = quantized
                    visual_metrics[variant_key] = fidelity
            except (RuntimeError, ValueError, ImportError) as error:
                LOGGER.warning(
                    "Condition %s at %s levels failed for %s: %s",
                    method,
                    level,
                    record.image_name,
                    error,
                )
                metric_rows.append(_blank_row(record, method, level, quality.low_quality))

        if record.image_name in visual_names:
            save_per_image_figures(
                visualization_dir,
                record,
                original,
                fov_mask,
                visual_images,
                visual_metrics,
                levels,
            )

    metrics_path = results_dir / "metrics.csv"
    write_csv(metrics_path, metric_rows, METRIC_COLUMNS)
    reports = write_statistics(results_dir, metric_rows)
    save_average_metric_plots(visualization_dir, reports["summary_rows"])
    save_grade_metric_plots(visualization_dir, reports["summary_rows"])
    save_minimum_level_table(visualization_dir, reports["minimum_acceptable_rows"])

    warnings = [str(data_metadata["split_overlap_note"])]
    if unreadable_images:
        warnings.append(f"{len(unreadable_images)} unreadable images were retained as low_quality rows with blank metrics.")
    if quality_counts:
        warnings.append(f"Low-quality flags by reason: {quality_counts}.")
    warnings.extend(details["reason"] for details in phase_status.values())
    summary: Dict[str, object] = {
        "study": "RAPiD-Twin retinal pixel quantization study",
        "seed": args.seed,
        "levels": levels,
        "kmeans_levels": kmeans_levels,
        "clahe_enabled": args.clahe,
        "image_metrics_device": "cpu",
        "model_inference": "skipped; importable phase models and checkpoints are unavailable",
        "selected_image_count": len(records),
        "generated_quantization_rows": generated_condition_count,
        "unreadable_images": unreadable_images,
        "low_quality_counts": quality_counts,
        "dataset": data_metadata,
        "phase_status": phase_status,
        "overlap_and_scope_warnings": warnings,
        "outputs": {
            "metrics": str(metrics_path),
            "summary_statistics": str(results_dir / "summary_statistics.csv"),
            "paired_tests": str(results_dir / "paired_wilcoxon_holm.csv"),
            "minimum_acceptable_levels": str(results_dir / "minimum_acceptable_levels.csv"),
            "figures": str(visualization_dir),
        },
    }
    summary_path = results_dir / "run_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %d metric rows to %s", len(metric_rows), metrics_path)
    LOGGER.info("Study outputs: %s", results_dir)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser with configurable study conditions."""
    parser = argparse.ArgumentParser(
        description="Compare retinal image fidelity after pixel-intensity quantization."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional image directory relative to --data-dir.")
    parser.add_argument("--labels-file", type=Path, default=None, help="Optional CSV with image and level columns.")
    parser.add_argument("--masks-dir", type=Path, default=None, help="Optional vessel ground-truth mask directory.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/quantization_study"))
    parser.add_argument("--levels", nargs="+", type=int, default=list(DEFAULT_LEVELS))
    parser.add_argument("--kmeans-levels", nargs="+", type=int, default=list(DEFAULT_KMEANS_LEVELS))
    parser.add_argument("--max-images", type=int, default=None, help="Optional fixed-seed stratified subset size.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-samples", type=int, default=10)
    parser.add_argument("--fov-threshold", type=int, default=5)
    parser.add_argument("--dark-threshold", type=float, default=15.0)
    parser.add_argument("--blur-threshold", type=float, default=5.0)
    parser.add_argument("--clahe", action="store_true", help="Add CLAHE-before-quantization conditions.")
    parser.add_argument("--clahe-clip-limit", type=float, default=2.0)
    parser.add_argument("--clahe-tile-grid-size", type=int, default=8)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a study from CLI arguments and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_study(args)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        LOGGER.error("Study could not start: %s", error)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
