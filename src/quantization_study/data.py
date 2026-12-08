"""Dataset discovery and deterministic label/mask matching."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
MASK_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    """One source image, optional DR grade, and optional vessel mask path."""

    image_path: Path
    image_name: str
    dr_grade: Optional[int]
    mask_path: Optional[Path]
    image_id: str = ""


def _resolve_optional_path(data_dir: Path, value: Optional[Path]) -> Optional[Path]:
    """Resolve an optional CLI path relative to the dataset root."""
    if value is None:
        return None
    return value if value.is_absolute() else data_dir / value


def _find_images_dir(data_dir: Path, override: Optional[Path]) -> Path:
    """Resolve the image directory for subset, KaggleHub, or mask-only input."""
    explicit = _resolve_optional_path(data_dir, override)
    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"Images directory does not exist: {explicit}")
        return explicit

    candidates = (
        data_dir / "images",
        data_dir / "resized_train" / "resized_train",
        data_dir / "resized_train",
        data_dir / "resized_train_cropped" / "resized_train_cropped",
        data_dir / "resized_train_cropped",
        data_dir / "data_drive" / "images",
        data_dir / "data_drive",
        data_dir,
    )
    for candidate in candidates:
        if candidate.is_dir() and any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in candidate.iterdir()
        ):
            return candidate
    raise FileNotFoundError(
        f"No image files found under {data_dir}. Expected images/, resized_train/, "
        "resized_train_cropped/, or image files directly under the data directory."
    )


def _find_labels_file(
    data_dir: Path,
    images_dir: Path,
    override: Optional[Path],
) -> Optional[Path]:
    """Resolve the subset or KaggleHub label CSV without assuming its location."""
    explicit = _resolve_optional_path(data_dir, override)
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Label CSV does not exist: {explicit}")
        return explicit

    if images_dir.name == "resized_train_cropped":
        candidates = (data_dir / "trainLabels_cropped.csv", data_dir / "subset_labels.csv")
    else:
        candidates = (data_dir / "subset_labels.csv", data_dir / "trainLabels.csv")
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _label_key(value: str) -> str:
    """Normalize a CSV image identifier to a filename stem."""
    return Path(value.strip().replace("\\", "/")).stem.casefold()


def _load_label_map(labels_path: Path) -> Dict[str, int]:
    """Load image-to-grade labels and validate the expected grade range."""
    with labels_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = {name.strip().casefold() for name in (reader.fieldnames or [])}
        if not {"image", "level"}.issubset(fieldnames):
            raise ValueError(
                f"Label CSV {labels_path} must contain 'image' and 'level' columns; "
                f"found {reader.fieldnames}."
            )
        image_column = next(name for name in reader.fieldnames or [] if name.strip().casefold() == "image")
        level_column = next(name for name in reader.fieldnames or [] if name.strip().casefold() == "level")
        labels: Dict[str, int] = {}
        for row_number, row in enumerate(reader, start=2):
            image_value = (row.get(image_column) or "").strip()
            level_value = (row.get(level_column) or "").strip()
            if not image_value or not level_value:
                continue
            try:
                grade = int(float(level_value))
            except ValueError as error:
                raise ValueError(
                    f"Invalid DR grade {level_value!r} in {labels_path}, row {row_number}."
                ) from error
            if grade < 0 or grade > 4:
                raise ValueError(
                    f"DR grade must be 0..4, got {grade} in {labels_path}, row {row_number}."
                )
            labels[_label_key(image_value)] = grade
    if not labels:
        raise ValueError(f"No valid image labels found in {labels_path}.")
    return labels


def _index_masks(masks_dir: Optional[Path]) -> Dict[str, Path]:
    """Index optional ground-truth masks by filename stem."""
    if masks_dir is None:
        return {}
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Masks directory does not exist: {masks_dir}")
    return {
        path.stem.casefold(): path
        for path in sorted(masks_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in MASK_EXTENSIONS
    }


def _match_mask(image_path: Path, masks: Dict[str, Path]) -> Optional[Path]:
    """Match masks by stem, accepting common manual-label suffixes."""
    image_stem = image_path.stem.casefold()
    direct = masks.get(image_stem)
    if direct is not None:
        return direct
    suffixes = ("_manual1", "_1stho", "_mask")
    candidates = [f"{image_stem}{suffix}" for suffix in suffixes]
    if image_stem.endswith("_test"):
        drive_stem = image_stem[:-len("_test")]
        candidates.extend(f"{drive_stem}{suffix}" for suffix in suffixes)
    return next((masks[key] for key in candidates if key in masks), None)


def stratified_subset(
    records: Sequence[ImageRecord],
    max_images: Optional[int],
    seed: int,
) -> List[ImageRecord]:
    """Select a reproducible approximately stratified subset when requested."""
    if max_images is None or max_images <= 0 or max_images >= len(records):
        return list(records)
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[ImageRecord]] = {}
    for record in records:
        key = str(record.dr_grade) if record.dr_grade is not None else "ungraded"
        groups.setdefault(key, []).append(record)

    group_keys = sorted(groups)
    if max_images < len(group_keys):
        selected_group_indices = rng.choice(len(group_keys), max_images, replace=False)
        selected_records = []
        for group_index in selected_group_indices:
            key = group_keys[int(group_index)]
            members = groups[key]
            selected_records.append(members[int(rng.integers(0, len(members)))])
        rng.shuffle(selected_records)
        return selected_records

    selected: List[ImageRecord] = []
    remaining: List[ImageRecord] = []
    target_per_group = max_images // len(group_keys)
    remainder = max_images % len(group_keys)
    for group_index, key in enumerate(group_keys):
        members = groups[key]
        order = rng.permutation(len(members)).tolist()
        quota = target_per_group + (1 if group_index < remainder else 0)
        quota = min(quota, len(members))
        selected.extend(members[index] for index in order[:quota])
        remaining.extend(members[index] for index in order[quota:])
    if len(selected) < max_images and remaining:
        order = rng.permutation(len(remaining))[: max_images - len(selected)]
        selected.extend(remaining[index] for index in order)
    rng.shuffle(selected)
    return selected


def stratified_per_grade_subset(
    records: Sequence[ImageRecord],
    per_grade: int,
    seed: int,
) -> List[ImageRecord]:
    """Select up to a fixed number of records from each grade with a fixed seed."""
    if per_grade <= 0:
        raise ValueError("--per-grade must be a positive integer.")
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[ImageRecord]] = {}
    for record in records:
        key = str(record.dr_grade) if record.dr_grade is not None else "ungraded"
        groups.setdefault(key, []).append(record)

    selected: List[ImageRecord] = []
    for key in sorted(groups):
        members = groups[key]
        order = rng.permutation(len(members))[:per_grade]
        selected.extend(members[int(index)] for index in order)
    rng.shuffle(selected)
    return selected


def load_image_records(
    data_dir: Path,
    images_dir: Optional[Path] = None,
    labels_file: Optional[Path] = None,
    masks_dir: Optional[Path] = None,
    max_images: Optional[int] = None,
    per_grade: int = 40,
    seed: int = 42,
) -> Tuple[List[ImageRecord], Dict[str, object]]:
    """Discover images, match grades/masks, and return dataset provenance notes."""
    data_dir = data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
    resolved_images = _find_images_dir(data_dir, images_dir)
    resolved_labels = _find_labels_file(data_dir, resolved_images, labels_file)
    resolved_masks = _resolve_optional_path(data_dir, masks_dir)
    if resolved_masks is None:
        repository_root = Path(__file__).resolve().parents[2]
        mask_candidates = (
            data_dir / "masks",
            data_dir / "data_drive" / "masks",
            data_dir / "data_drive" / "1st_manual",
            repository_root / "data_drive" / "masks",
            repository_root / "data_drive" / "1st_manual",
        )
        resolved_masks = next((candidate for candidate in mask_candidates if candidate.is_dir()), None)

    label_map = _load_label_map(resolved_labels) if resolved_labels is not None else {}
    mask_map = _index_masks(resolved_masks)
    image_paths = sorted(
        path
        for path in resolved_images.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No supported images found in {resolved_images}.")

    records: List[ImageRecord] = []
    missing_labels = 0
    missing_masks = 0
    for image_path in image_paths:
        grade = label_map.get(image_path.stem.casefold()) if label_map else None
        if label_map and grade is None:
            missing_labels += 1
            continue
        mask_path = _match_mask(image_path, mask_map)
        if mask_map and mask_path is None:
            missing_masks += 1
        records.append(
            ImageRecord(
                image_path=image_path,
                image_name=image_path.name,
                dr_grade=grade,
                mask_path=mask_path,
                image_id=image_path.relative_to(resolved_images).as_posix(),
            )
        )

    if not label_map and not mask_map:
        raise FileNotFoundError(
            f"No DR labels or vessel masks found for {resolved_images}. Pass --labels-file "
            "for a classification dataset, or --masks-dir for a mask-only dataset."
        )
    if not records:
        raise ValueError(
            f"No images matched labels in {resolved_labels}; check the image column and filename stems."
        )
    if missing_labels:
        print(f"Warning: skipped {missing_labels} images without matching labels in {resolved_labels}.")
    if missing_masks:
        print(f"Warning: {missing_masks} images have no matching mask under {resolved_masks}.")

    selected = (
        stratified_subset(records, max_images, seed)
        if max_images is not None
        else stratified_per_grade_subset(records, per_grade, seed)
    )
    source_split = "training_partition" if (
        resolved_images.name.casefold().startswith("train")
        or (resolved_labels is not None and "trainlabels" in resolved_labels.name.casefold())
    ) else "unspecified"
    overlap_note = (
        "Input paths identify a training partition. Patient-level IDs and split manifests "
        "are unavailable, so overlap with upstream model training cannot be ruled out."
        if source_split == "training_partition"
        else "No patient-level IDs or split manifest were found; upstream training overlap cannot be ruled out."
    )
    metadata: Dict[str, object] = {
        "data_dir": str(data_dir),
        "images_dir": str(resolved_images),
        "labels_file": str(resolved_labels) if resolved_labels is not None else None,
        "masks_dir": str(resolved_masks) if resolved_masks is not None else None,
        "available_images": len(records),
        "selected_images": len(selected),
        "per_grade_sample_limit": per_grade if max_images is None else None,
        "source_split": source_split,
        "split_overlap_note": overlap_note,
        "masked_image_count": sum(record.mask_path is not None for record in selected),
        "grade_counts": {
            str(grade): sum(record.dr_grade == grade for record in selected)
            for grade in range(5)
            if any(record.dr_grade == grade for record in selected)
        },
    }
    return selected, metadata
