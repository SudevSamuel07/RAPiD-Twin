"""Focused tests for quantization and dataset discovery."""

from __future__ import annotations

import builtins
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from .data import load_image_records, stratified_per_grade_subset
from .proxy import ResNet50Features, frangi_vessel_mask
from .run import _conditions
from .schema import new_metric_row
from .statistics import minimum_acceptable_rows, paired_wilcoxon_rows
from .image_ops import (
    field_of_view_mask,
    image_fidelity_metrics,
    quantize_green,
    quantize_kmeans,
    quantize_uniform_rgb,
)


class QuantizationStudyTests(unittest.TestCase):
    """Verify core pixel transforms, FOV metrics, and supported data layouts."""

    def test_uniform_rgb_quantizer_uses_configured_levels(self) -> None:
        """Uniform quantization reconstructs values from the configured grid."""
        image = np.array([[[0, 127, 255], [42, 128, 214]]], dtype=np.uint8)
        quantized = quantize_uniform_rgb(image, 4)
        allowed = np.rint(np.arange(4) * (255.0 / 3.0)).astype(np.uint8)
        for channel in range(3):
            self.assertTrue(set(np.unique(quantized[:, :, channel])).issubset(set(allowed)))

    def test_green_quantizer_preserves_other_channels(self) -> None:
        """Green-only quantization leaves red and blue pixels unchanged."""
        image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        quantized = quantize_green(image, 8)
        np.testing.assert_array_equal(quantized[:, :, 0], image[:, :, 0])
        np.testing.assert_array_equal(quantized[:, :, 2], image[:, :, 2])
        self.assertLessEqual(np.unique(quantized[:, :, 1]).size, 8)

    def test_kmeans_fits_and_reconstructs_inside_fov(self) -> None:
        """K-means uses FOV pixels and leaves the outside region untouched."""
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        image[:12, :, 0] = 220
        image[12:, :, 1] = 180
        fov = np.zeros((24, 24), dtype=bool)
        fov[3:21, 3:21] = True
        quantized = quantize_kmeans(image, fov, clusters=4, random_state=7, fit_sample_size=200)
        self.assertEqual(quantized.shape, image.shape)
        self.assertLessEqual(np.unique(quantized[fov], axis=0).shape[0], 4)
        np.testing.assert_array_equal(quantized[~fov], image[~fov])

    def test_fov_empty_and_fundus_regions(self) -> None:
        """FOV detection returns empty for black images and isolates a disk."""
        empty = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertFalse(field_of_view_mask(empty).any())
        rows, columns = np.ogrid[:64, :64]
        disc = (rows - 32) ** 2 + (columns - 32) ** 2 < 25**2
        image = np.zeros_like(empty)
        image[disc] = (120, 80, 45)
        mask = field_of_view_mask(image)
        self.assertGreater(int(mask.sum()), 0)
        self.assertLess(int(mask.sum()), mask.size)

    def test_fidelity_metrics_ignore_pixels_outside_fov(self) -> None:
        """MSE/SSIM use only FOV pixels and theoretical size uses FOV area."""
        original = np.zeros((10, 10, 3), dtype=np.uint8)
        quantized = original.copy()
        fov = np.zeros((10, 10), dtype=bool)
        fov[2:8, 2:8] = True
        quantized[~fov] = 255
        metrics = image_fidelity_metrics(original, quantized, fov, bits_per_pixel=24.0)
        self.assertEqual(metrics["mse"], 0.0)
        self.assertAlmostEqual(metrics["ssim"], 1.0, places=6)
        self.assertAlmostEqual(metrics["storage_kb"], 36 * 24 / 8 / 1024)
        self.assertGreater(metrics["png_size_kb"], 0.0)

    def test_green_channel_metrics_ignore_red_and_blue(self) -> None:
        """Green-only fidelity does not include unchanged or altered RGB side channels."""
        original = np.zeros((12, 12, 3), dtype=np.uint8)
        quantized = original.copy()
        fov = np.ones((12, 12), dtype=bool)
        original[:, :, 1] = 100
        quantized[:, :, 1] = 110
        quantized[:, :, 0] = 250
        metrics = image_fidelity_metrics(original, quantized, fov, bits_per_pixel=8.0)
        self.assertAlmostEqual(metrics["green_only_mse"], 100.0)
        self.assertAlmostEqual(metrics["rgb_green_channel_mse"], 100.0)
        self.assertAlmostEqual(metrics["green_only_psnr"], metrics["rgb_green_channel_psnr"])
        self.assertLess(metrics["green_only_mse"], metrics["mse"])
        self.assertGreater(metrics["green_only_png_size_kb"], 0.0)
        self.assertLess(metrics["green_only_png_size_kb"], metrics["png_size_kb"])

    def test_metric_rows_include_proxy_sources(self) -> None:
        """Proxy provenance has explicit CSV columns."""
        row = new_metric_row(
            image_name="sample.png",
            image_id="nested/sample.png",
            dr_grade=1,
            low_quality=False,
            method="uniform_rgb",
            levels=8,
            bits_per_pixel=9.0,
            metrics={
                "segmentation_source": "proxy_frangi_otsu",
                "embedding_source": "proxy_imagenet_resnet50",
                "classifier_source": "not_run",
            },
        )
        self.assertEqual(row["segmentation_source"], "proxy_frangi_otsu")
        self.assertEqual(row["embedding_source"], "proxy_imagenet_resnet50")
        self.assertEqual(row["classifier_source"], "not_run")

    def test_missing_torchvision_has_actionable_error(self) -> None:
        """An unavailable optional embedding dependency gives an install hint."""
        original_import = builtins.__import__

        def without_torchvision(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "torchvision.models":
                raise ImportError("simulated missing torchvision")
            return original_import(name, globals, locals, fromlist, level)

        with patch("builtins.__import__", side_effect=without_torchvision):
            with self.assertRaisesRegex(RuntimeError, "Install compatible versions"):
                ResNet50Features()

    def test_paired_tests_use_unique_relative_image_ids(self) -> None:
        """Same basenames in separate folders remain distinct Wilcoxon pairs."""
        rows = [
            {"image_name": "same.png", "image_id": "left/same.png", "method": "baseline", "levels": 256, "mse": 0.0},
            {"image_name": "same.png", "image_id": "right/same.png", "method": "baseline", "levels": 256, "mse": 0.0},
            {"image_name": "same.png", "image_id": "left/same.png", "method": "uniform_rgb", "levels": 8, "mse": 2.0},
            {"image_name": "same.png", "image_id": "right/same.png", "method": "uniform_rgb", "levels": 8, "mse": 4.0},
        ]
        result = next(
            row for row in paired_wilcoxon_rows(rows)
            if row["method"] == "uniform_rgb" and row["levels"] == "8" and row["metric"] == "mse"
        )
        self.assertEqual(result["n_pairs"], 2)

    def test_custom_levels_keep_the_eight_level_green_condition(self) -> None:
        """The green sweep includes the study's required 8-level condition."""
        conditions = _conditions((256, 64, 16), (32, 4), False)
        self.assertIn(("uniform_green", "uniform_green", 8), conditions)

    def test_per_grade_sampling_is_reproducible_and_capped(self) -> None:
        """Per-grade sampling caps each group independently and is seed-stable."""
        from .data import ImageRecord

        records = [
            ImageRecord(Path(f"{grade}_{index}.png"), f"{grade}_{index}.png", grade, None)
            for grade in (0, 1)
            for index in range(5)
        ]
        first = stratified_per_grade_subset(records, per_grade=2, seed=13)
        second = stratified_per_grade_subset(records, per_grade=2, seed=13)
        self.assertEqual([item.image_name for item in first], [item.image_name for item in second])
        self.assertEqual({grade: sum(item.dr_grade == grade for item in first) for grade in (0, 1)}, {0: 2, 1: 2})

    def test_frangi_proxy_returns_a_fov_limited_mask(self) -> None:
        """The classical segmentation proxy never labels pixels outside the FOV."""
        green = np.full((32, 32), 180, dtype=np.uint8)
        green[14:18, 4:28] = 30
        fov = np.zeros((32, 32), dtype=bool)
        fov[2:30, 2:30] = True
        result = frangi_vessel_mask(green, fov)
        self.assertEqual(result.shape, green.shape)
        self.assertFalse(result[~fov].any())

    def test_summary_acceptance_criteria_include_grade_breakdown(self) -> None:
        """Summary selects the lowest level passing each configured criterion."""
        rows = [
            {
                "image_name": "sample.png", "dr_grade": 2, "method": "baseline", "levels": 256,
                "ssim": 1.0, "seg_agreement_dice": 1.0, "embedding_cosine": 1.0, "classifier_kappa": 0.8,
            },
            {
                "image_name": "sample.png", "dr_grade": 2, "method": "uniform_rgb", "levels": 16,
                "ssim": 0.96, "seg_agreement_dice": 0.99, "embedding_cosine": 0.96, "classifier_kappa": 0.76,
            },
            {
                "image_name": "sample.png", "dr_grade": 2, "method": "uniform_rgb", "levels": 8,
                "ssim": 0.94, "seg_agreement_dice": 0.97, "embedding_cosine": 0.94, "classifier_kappa": 0.7,
            },
        ]
        summary = minimum_acceptable_rows(rows)
        grade_rows = [row for row in summary if row["scope"] == "grade" and row["dr_grade"] == 2]
        passed = {row["phase"]: row["minimum_levels"] for row in grade_rows}
        self.assertEqual(passed["ssim_threshold"], 16)
        self.assertEqual(passed["agreement_dice_within_2pct"], 16)
        self.assertEqual(passed["embedding_cosine_threshold"], 16)
        classifier = next(row for row in grade_rows if row["phase"] == "classifier_kappa_within_tolerance")
        self.assertEqual(classifier["status"], "not_applicable_grade_scope")

    def test_classifier_kappa_tolerance_is_configurable(self) -> None:
        """Classifier acceptance uses the configured relative baseline tolerance."""
        rows = [
            {
                "image_name": "sample.png", "dr_grade": 2, "method": "baseline", "levels": 256,
                "ssim": 1.0, "seg_agreement_dice": 1.0, "embedding_cosine": 1.0, "classifier_kappa": 0.8,
            },
            {
                "image_name": "sample.png", "dr_grade": 2, "method": "uniform_rgb", "levels": 16,
                "ssim": 0.95, "seg_agreement_dice": 0.99, "embedding_cosine": 0.95, "classifier_kappa": 0.74,
            },
            {
                "image_name": "sample.png", "dr_grade": 2, "method": "uniform_rgb", "levels": 8,
                "ssim": 0.95, "seg_agreement_dice": 0.99, "embedding_cosine": 0.95, "classifier_kappa": 0.70,
            },
        ]
        summary = minimum_acceptable_rows(rows, classifier_kappa_tolerance=0.10)
        classifier = next(
            row for row in summary
            if row["phase"] == "classifier_kappa_within_tolerance" and row["scope"] == "all"
        )
        self.assertEqual(classifier["minimum_levels"], 16)

    def test_nested_kaggle_layout_matches_stems_and_grades(self) -> None:
        """KaggleHub's nested image folder and extensionless CSV IDs resolve."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "resized_train" / "resized_train"
            images_dir.mkdir(parents=True)
            Image.fromarray(np.full((16, 16, 3), 100, dtype=np.uint8)).save(
                images_dir / "image_a.jpeg"
            )
            Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8)).save(
                images_dir / "image_b.jpeg"
            )
            with (root / "trainLabels.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=("image", "level"))
                writer.writeheader()
                writer.writerows(({"image": "image_a", "level": 0}, {"image": "image_b", "level": 4}))

            records, metadata = load_image_records(root, max_images=2, seed=11)
            self.assertEqual({record.image_name for record in records}, {"image_a.jpeg", "image_b.jpeg"})
            self.assertEqual({record.dr_grade for record in records}, {0, 4})
            self.assertEqual(metadata["source_split"], "training_partition")

    def test_mask_only_dataset_is_supported(self) -> None:
        """An images/masks layout loads without DR grades or a label CSV."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "images"
            masks_dir = root / "masks"
            images_dir.mkdir()
            masks_dir.mkdir()
            Image.fromarray(np.full((12, 12, 3), 100, dtype=np.uint8)).save(images_dir / "drive_01.png")
            Image.fromarray(np.zeros((12, 12), dtype=np.uint8)).save(masks_dir / "drive_01.png")

            records, metadata = load_image_records(root, seed=42)
            self.assertEqual(len(records), 1)
            self.assertIsNone(records[0].dr_grade)
            self.assertEqual(records[0].mask_path, masks_dir / "drive_01.png")
            self.assertEqual(metadata["masked_image_count"], 1)

    def test_drive_test_image_matches_gif_manual_mask(self) -> None:
        """Standard DRIVE test-image and manual-mask filenames are paired."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "images"
            masks_dir = root / "masks"
            images_dir.mkdir()
            masks_dir.mkdir()
            Image.fromarray(np.full((12, 12, 3), 100, dtype=np.uint8)).save(
                images_dir / "01_test.tif"
            )
            Image.fromarray(np.zeros((12, 12), dtype=np.uint8)).save(
                masks_dir / "01_manual1.gif"
            )

            records, metadata = load_image_records(root, seed=42)
            self.assertEqual(records[0].mask_path, masks_dir / "01_manual1.gif")
            self.assertEqual(metadata["masked_image_count"], 1)


if __name__ == "__main__":
    unittest.main()
