# Dataset Provenance and Handling

## Audit-derived observations
A historical physiology run reported 2,000 windows: 138 MIMIC-IV Demo, 1,586 synthetic augmentation, and 276 VitalDB. This is run-specific, not necessarily current filesystem truth. Synthetic data represents 79.3%. MIMIC-IV Demo is a demo subset. VitalDB channel assignment is heuristic. WESAD fallback can synthesize windows if real subject files are absent. PMData produced no windows in the recorded manual-download run.

The workspace contains retinal image/mask directories and a REFUGE model artifact. Dataset licence and redistribution permissions must be confirmed from original terms; presence in the workspace does not grant redistribution rights.

## Patient identity and splits
Patient-wise split isolation has not been established across modalities. Some paths use random image/window splits. Before scientific claims, record dataset version, patient/stay ID, sample ID, acquisition time, preprocessing, and split assignment. Check duplicates and cross-split overlap. Never use row order as a substitute for patient identity.

## Publishing
Keep raw data outside Git. Document official dataset names, versions, access and citation requirements only after verification. Do not publish private exports or patient data. Exclude `datasets/kaggle.json`; rotate its token if it has ever been exposed.
