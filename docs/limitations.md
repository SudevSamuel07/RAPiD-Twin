# Limitations and Required Work

1. No end-to-end real-patient multimodal evaluation is established.
2. Fusion alignment is row-index-based, not patient-ID-based.
3. Patient-wise split isolation and leakage checks are incomplete.
4. Physiology, temporal, and disease-head experiments include substantial synthetic data.
5. Segmentation threshold tuning used the validation set.
6. Graph training count includes sampler draws, not proven unique images.
7. Retinal encoder train/validation extraction counts conflict with upstream counts.
8. Temporal model padding is not correctly masked; quantile order is not enforced; anomaly scores are uncalibrated.
9. Biomarker code is unexecuted; B12 composite routine is not called; physical calibration is unvalidated.
10. Reliability and API notebooks are unexecuted; API can fall back to stub/random weights.
11. No external cohort, prospective evaluation, clinical calibration, regulatory review, or clinician oversight is documented.

This is an experimental research prototype, not a diagnostic or clinical decision-support product.
