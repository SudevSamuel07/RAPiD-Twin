"""Focused tests for quantization and dataset discovery."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from .data import load_image_records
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


if __name__ == "__main__":
    unittest.main()
