"""Availability report for optional, notebook-only RAPiD-Twin phases."""

from __future__ import annotations

import logging
from typing import Dict


PHASE_STATUS: Dict[str, Dict[str, str]] = {
    "phase_1_segmentation": {
        "status": "skipped",
        "expected_checkpoint": "Digital Twin/checkpoint/best_seg_model.pt",
        "reason": (
            "AttentionUNet and inference code are defined inside notebooks/02_phase1_segmentation_finetune.ipynb; "
            "there is no importable source module or checkpoint in this checkout."
        ),
    },
    "phase_2_graph_gnn": {
        "status": "skipped",
        "expected_checkpoint": "Digital Twin/checkpoint/retinal_gnn_v2.pt",
        "reason": (
            "build_vascular_graph_v2 and RetinalGraphTransformer are defined inside "
            "notebooks/03_phase2_graph_gnn.ipynb; there is no importable source module or checkpoint in this checkout."
        ),
    },
    "phase_3_retinal_encoder": {
        "status": "skipped",
        "expected_checkpoint": "Digital Twin/checkpoint/retinal_encoder_best.pt",
        "reason": (
            "RetinalStructureEncoder and its inference helpers are defined inside "
            "notebooks/04_phase3_retinal_encoder.ipynb; there is no importable source module or checkpoint in this checkout."
        ),
    },
    "phase_8_biomarkers": {
        "status": "skipped",
        "expected_checkpoint": "none",
        "reason": (
            "BiomarkerExtractor and build_vascular_graph are defined inside "
            "notebooks/09_phase8_biomarkers.ipynb, which is source-only and has no importable module."
        ),
    },
}


def log_phase_availability(logger: logging.Logger) -> Dict[str, Dict[str, str]]:
    """Log explicit reasons for each phase omitted from this study run."""
    for phase, details in PHASE_STATUS.items():
        logger.warning(
            "%s skipped: %s Expected checkpoint: %s",
            phase,
            details["reason"],
            details["expected_checkpoint"],
        )
    return {phase: dict(details) for phase, details in PHASE_STATUS.items()}
