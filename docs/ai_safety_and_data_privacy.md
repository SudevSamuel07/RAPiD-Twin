# AI Safety, Health Data Privacy, and Responsible Use

## Project status

RAPiD-Twin is an experimental research prototype. It has not been validated for diagnosis, screening, triage, treatment selection, prognosis, or clinical decision support. Model outputs must not be used to make decisions about an individual's health. The project is not a medical device and has no documented regulatory clearance.

## Health and participant data

The audited workspace includes wearable-provider exports and datasets that may contain participant-level or health-related information. Treat these files as sensitive even when names are replaced by codes. A folder label or pseudonymous identifier does not make a record anonymous. Do not publish or upload raw records, patient/stay identifiers, timestamps that can enable re-identification, free-text notes, access tokens, or provider credentials.

Before any dataset is used or redistributed, confirm its source, licence, consent or other lawful basis, access conditions, permitted purpose, retention requirements, and citation rules. The presence of a dataset in a working directory is not permission to publish it. Keep private exports and restricted datasets outside the public repository.

## Synthetic and real data must remain distinguishable

Clearly label synthetic, augmented, demo, and real-world data in code, documentation, experiment tables, and plots. Do not describe synthetic evaluation as clinical validation. Do not combine results across data sources without reporting source composition, missingness, split method, and patient-level isolation checks.

The audited physiology experiment was synthetic-heavy. The disease-head experiment used a synthetic multitask dataset. The temporal model was trained and demonstrated on synthetic longitudinal sequences. These results do not establish performance on real patients.

## Model and output safeguards

- Do not present model scores as diagnoses or probabilities of disease unless calibration and clinical validity have been established for the intended population and use.
- Do not expose inference endpoints that can silently fall back to stub or randomly initialized weights. Fail closed if a compatible, verified model checkpoint is unavailable.
- Do not interpret attention weights, feature attributions, anomaly scores, or conformal intervals as clinical explanations without task-specific validation.
- Evaluate subgroup performance, missing-data behavior, calibration, distribution shift, and failure modes before any future human-facing study.
- Keep a human expert responsible for any future research protocol involving health-related decisions.

## AI services and external tools

Do not send identifiable or sensitive health data to public AI assistants, hosted model APIs, analytics services, or third-party debugging tools unless the data owner has approved the transfer and the service terms, security controls, location, retention, and legal basis have been reviewed. Use synthetic or properly de-identified examples for public issue reports and demonstrations.

## Security controls for this repository

Exclude `datasets/kaggle.json`, `.env` files, tokens, credentials, wearable exports, raw datasets, model checkpoints, caches, and generated patient-level outputs. Review notebook outputs and metadata, not only source cells. If a credential was exposed publicly, revoke it and issue a replacement. A `.gitignore` rule does not remove a file that has already been committed.

## Responsible-use statement

This repository is published for research and engineering discussion. It is not intended for clinical use, and no claim of safety, fairness, diagnostic accuracy, or patient benefit is made. Any future evaluation involving people or health data requires appropriate ethics, privacy, security, and institutional review before it begins.
