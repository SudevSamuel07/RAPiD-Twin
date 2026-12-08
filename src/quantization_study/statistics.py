"""Summary statistics, paired tests, and minimum-level acceptance reports."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SUMMARY_METRICS = (
    "mse",
    "psnr",
    "ssim",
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
    "biomarker_rel_error",
)


def _numeric(value: object) -> Optional[float]:
    """Convert a CSV-compatible value to a finite float when possible."""
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def summarize_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Summarize every numeric metric by method/level and by DR grade."""
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, object]]] = {}
    for row in rows:
        method = str(row.get("method", ""))
        levels = str(row.get("levels", ""))
        grade = row.get("dr_grade")
        groups.setdefault(("overall", "", method, levels), []).append(row)
        if grade not in (None, ""):
            groups.setdefault(("grade", str(grade), method, levels), []).append(row)

    summaries: List[Dict[str, object]] = []
    for (scope, grade, method, levels), group in sorted(groups.items()):
        for metric in SUMMARY_METRICS:
            values = [number for row in group if (number := _numeric(row.get(metric))) is not None]
            summaries.append(
                {
                    "scope": scope,
                    "dr_grade": grade,
                    "method": method,
                    "levels": levels,
                    "metric": metric,
                    "count": len(values),
                    "mean": float(np.mean(values)) if values else "",
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else ""),
                    "median": float(np.median(values)) if values else "",
                }
            )
    return summaries


def _holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply Holm step-down family-wise error correction."""
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[int(index)])
        running_max = max(running_max, value)
        adjusted[int(index)] = running_max
    return adjusted.tolist()


def paired_wilcoxon_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Compare each quantized level with the per-image 256-level baseline."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return [
            {
                "scope": "all",
                "dr_grade": "",
                "method": "",
                "levels": "",
                "metric": "",
                "n_pairs": 0,
                "p_value": "",
                "p_holm": "",
                "status": "scipy_unavailable",
            }
        ]

    baseline = {
        str(row["image_name"]): row
        for row in rows
        if row.get("method") == "baseline" and str(row.get("levels")) == "256"
    }
    conditions = sorted(
        {
            (str(row.get("method", "")), str(row.get("levels", "")))
            for row in rows
            if row.get("method") != "baseline"
        }
    )
    test_metrics = ("seg_agreement_dice", "gnn_cosine", "encoder_cosine")
    raw_tests: List[Dict[str, object]] = []
    for method, levels in conditions:
        condition_rows = [
            row for row in rows
            if str(row.get("method")) == method and str(row.get("levels")) == levels
        ]
        scopes: List[Tuple[str, Optional[int], List[Dict[str, object]]]] = [
            ("all", None, condition_rows)
        ]
        grades = sorted(
            {int(row["dr_grade"]) for row in condition_rows if row.get("dr_grade") not in (None, "")}
        )
        for grade in grades:
            scopes.append(
                ("grade", grade, [row for row in condition_rows if row.get("dr_grade") == grade])
            )
        for metric in test_metrics:
            for scope, grade, scoped_rows in scopes:
                baseline_values: List[float] = []
                quantized_values: List[float] = []
                for row in scoped_rows:
                    reference = baseline.get(str(row.get("image_name")))
                    if reference is None:
                        continue
                    base_value = _numeric(reference.get(metric))
                    quant_value = _numeric(row.get(metric))
                    if base_value is not None and quant_value is not None:
                        baseline_values.append(base_value)
                        quantized_values.append(quant_value)
                result: Dict[str, object] = {
                    "scope": scope,
                    "dr_grade": "" if grade is None else grade,
                    "method": method,
                    "levels": levels,
                    "metric": metric,
                    "n_pairs": len(baseline_values),
                    "p_value": "",
                    "p_holm": "",
                    "status": "skipped_insufficient_pairs",
                }
                if len(baseline_values) >= 2:
                    try:
                        statistic = wilcoxon(
                            baseline_values,
                            quantized_values,
                            zero_method="wilcox",
                            alternative="two-sided",
                            method="auto",
                        )
                        result["p_value"] = float(statistic.pvalue)
                        result["status"] = "tested"
                    except ValueError:
                        result["p_value"] = 1.0
                        result["status"] = "tested_all_differences_zero"
                raw_tests.append(result)

    families: Dict[Tuple[str, str, str], List[int]] = {}
    for index, result in enumerate(raw_tests):
        if result["status"] == "tested":
            family = (str(result["scope"]), str(result["dr_grade"]), str(result["metric"]))
            families.setdefault(family, []).append(index)
    for indices in families.values():
        p_values = [float(raw_tests[index]["p_value"]) for index in indices]
        adjusted = _holm_adjust(p_values)
        for index, value in zip(indices, adjusted):
            raw_tests[index]["p_holm"] = value
    return raw_tests


def minimum_acceptable_rows(
    rows: Sequence[Dict[str, object]],
    agreement_drop: float = 0.02,
    cosine_threshold: float = 0.95,
) -> List[Dict[str, object]]:
    """Find the coarsest tested level passing each available phase criterion."""
    specifications = (
        ("phase_1_segmentation", "seg_agreement_dice", "relative_to_baseline"),
        ("phase_2_gnn", "gnn_cosine", "absolute_threshold"),
        ("phase_3_encoder", "encoder_cosine", "absolute_threshold"),
    )
    scopes: List[Tuple[str, Optional[int]]] = [("all", None)]
    grades = sorted(
        {int(row["dr_grade"]) for row in rows if row.get("dr_grade") not in (None, "")}
    )
    scopes.extend(("grade", grade) for grade in grades)
    methods = sorted({str(row.get("method")) for row in rows if row.get("method") != "baseline"})
    result_rows: List[Dict[str, object]] = []
    baseline = {
        str(row["image_name"]): row
        for row in rows
        if row.get("method") == "baseline" and str(row.get("levels")) == "256"
    }

    for phase, metric, threshold_kind in specifications:
        for scope, grade in scopes:
            for method in methods:
                candidates: List[Tuple[int, float, float]] = []
                levels = sorted(
                    {
                        int(row["levels"])
                        for row in rows
                        if row.get("method") == method
                        and str(row.get("levels", "")).isdigit()
                        and (scope == "all" or row.get("dr_grade") == grade)
                    }
                )
                for level in levels:
                    selected = [
                        row for row in rows
                        if row.get("method") == method
                        and str(row.get("levels")) == str(level)
                        and (scope == "all" or row.get("dr_grade") == grade)
                    ]
                    observed: List[float] = []
                    baseline_values: List[float] = []
                    for row in selected:
                        value = _numeric(row.get(metric))
                        reference = baseline.get(str(row.get("image_name")))
                        base = _numeric(reference.get(metric)) if reference is not None else None
                        if value is not None and base is not None:
                            observed.append(value)
                            baseline_values.append(base)
                    if observed:
                        candidates.append((level, float(np.mean(observed)), float(np.mean(baseline_values))))

                if threshold_kind == "relative_to_baseline":
                    passes = [item for item in candidates if item[1] >= item[2] * (1.0 - agreement_drop)]
                    threshold = f"within {agreement_drop:.1%} of paired 256-level baseline"
                else:
                    passes = [item for item in candidates if item[1] > cosine_threshold]
                    threshold = f"> {cosine_threshold:.3f}"
                best = min(passes, key=lambda item: item[0]) if passes else None
                result_rows.append(
                    {
                        "phase": phase,
                        "scope": scope,
                        "dr_grade": "" if grade is None else grade,
                        "method": method,
                        "metric": metric,
                        "minimum_levels": best[0] if best is not None else "",
                        "threshold": threshold,
                        "mean_at_minimum": best[1] if best is not None else "",
                        "status": "evaluated" if best is not None else (
                            "no_level_passed" if candidates else "not_evaluated_phase_unavailable"
                        ),
                    }
                )
    result_rows.append(
        {
            "phase": "phase_8_biomarkers",
            "scope": "all",
            "dr_grade": "",
            "method": "",
            "metric": "biomarker_rel_error",
            "minimum_levels": "",
            "threshold": "not specified",
            "mean_at_minimum": "",
            "status": "not_evaluated_no_acceptance_threshold_or_importable_extractor",
        }
    )
    return result_rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    """Write stable, UTF-8 CSV output with an explicit header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_statistics(results_dir: Path, rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Write grouped summaries, paired tests, and acceptance tables."""
    summary_rows = summarize_rows(rows)
    summary_fields = ("scope", "dr_grade", "method", "levels", "metric", "count", "mean", "std", "median")
    write_csv(results_dir / "summary_statistics.csv", summary_rows, summary_fields)

    test_rows = paired_wilcoxon_rows(rows)
    test_fields = (
        "scope", "dr_grade", "method", "levels", "metric", "n_pairs",
        "p_value", "p_holm", "status",
    )
    write_csv(results_dir / "paired_wilcoxon_holm.csv", test_rows, test_fields)

    acceptance_rows = minimum_acceptable_rows(rows)
    acceptance_fields = (
        "phase", "scope", "dr_grade", "method", "metric", "minimum_levels",
        "threshold", "mean_at_minimum", "status",
    )
    write_csv(results_dir / "minimum_acceptable_levels.csv", acceptance_rows, acceptance_fields)
    return {
        "summary_rows": summary_rows,
        "paired_test_rows": test_rows,
        "minimum_acceptable_rows": acceptance_rows,
    }
