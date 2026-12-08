# RAPiD-Twin
## Retina-Anchored Physiological Digital Twin

RAPiD-Twin is an experimental multimodal research prototype exploring the combination of retinal vascular structure, fundus-image representations, physiological time series, and longitudinal health-state modelling.

> **Research status:** The audit does not establish a validated, matched-patient, end-to-end clinical digital twin. Several modules have historical notebook execution evidence; others are synthetic experiments or source-only designs. Cross-modal patient identity alignment has not been established.

## Intended architecture

```mermaid
flowchart TD
 A[Fundus image] --> B[Vessel segmentation]
 B --> C[Vessel graph extraction]
 C --> D[Graph neural encoder]
 A --> E[Retinal image encoder]
 F[Physiological time series] --> G[Physiology encoder]
 D --> H[Multimodal fusion]
 E --> H
 G --> H
 H --> I[Temporal state model]
 I --> J[Experimental disease heads]
 B --> K[Biomarker extraction]
 J --> L[Reliability concepts]
 K --> L
 L --> M[Proposed API]
```

This is an intended module architecture, not proof that the modules are integrated into a live patient-level pipeline.

## Phase status

| Phase | Module | Audited evidence |
|---|---|---|
| 1 | Retinal segmentation | Historical training/evaluation outputs and multiple checkpoint candidates |
| 2 | Graph extraction/GNN | Historical extraction, training, checkpoint reload, and embedding outputs; source-image row mapping unresolved |
| 3 | Retinal encoder | Architecture and smoke-test outputs; extraction counts and saved artifacts need reconciliation |
| 4 | Physiology | Historical synthetic-heavy reconstruction experiment |
| 5 | Fusion | Smoke tests and historical training outputs; row-index matching does not establish patient alignment |
| 6 | Temporal twin | Synthetic training/demo and random-input smoke tests; variable-length padding issue identified |
| 7 | Disease heads | Synthetic multitask experiment only |
| 8 | Biomarkers | Source-level; notebook code cells unexecuted |
| 9 | Reliability | Source-level; notebook code cells unexecuted |
| 10 | API/deployment | Embedded FastAPI/Celery/container templates; notebook unexecuted and generated deployment artifacts absent |

See [`docs/experiments_and_results.md`](docs/experiments_and_results.md), [`docs/limitations.md`](docs/limitations.md), and [`docs/phases/`](docs/phases/).

## Selected historical observations

- **Segmentation:** saved fine-tuning validation Dice 0.7836; a threshold sweep selected 0.75 with Dice 0.8199 on that same validation set. The latter is not an independent test score.
- **GNN:** best saved validation NT-Xent loss 0.0671; embeddings were recorded as `[1599,256]` train and `[185,256]` validation. Training entries include sampler draws and are not established as unique images.
- **Physiology:** best saved validation reconstruction MSE approximately 0.01426 on a dataset where 79.3% of the 2,000 recorded windows were synthetic.
- **Fusion:** historical best validation loss 0.006966; the training objective was not independently recoverable from the inspected notebook, and row-index matching does not establish patient identity.
- **Temporal:** historical best validation loss 0.0276 on synthetic data; variable-length padding was not masked correctly.
- **Disease heads:** saved metrics came from `SyntheticMultiTaskDataset`, not real-patient data.

These are notebook-recorded historical observations, not independently reproduced clinical performance metrics.

## Data and publication safety

The audited workspace contained large dataset/checkpoint files and a potential credential file at `datasets/kaggle.json`. Do not publish the workspace wholesale. Exclude credentials, participant-level records, wearable exports, raw datasets, archives, caches, and model checkpoints by default. Verify dataset terms and inspect notebook outputs before any public upload.

Quantization-study inputs under `data_drive/` and general `datasets/` paths are not fully ignored by `.gitignore`; keep these directories and any generated study images unstaged and uncommitted.

## Reproducibility

The audit covered 37 notebook paths: 36 parsed successfully and one root-level `DT.ipynb` was a malformed fragment. Across parsed notebooks, 557 code cells were found (366 marked executed, 191 unexecuted), with 8 saved errors and 2 exact duplicate groups. Execution counters and saved outputs are historical evidence, not proof that the notebooks can be rerun today.

## Quantization study (extension)

### Objective

Measure how reducing pixel-intensity levels in retinal fundus images affects image fidelity and downstream vessel/embedding stability, and identify the minimum number of levels that stays close to the unquantized 256-level baseline.

### Research questions

1. How do PSNR, SSIM, and file size change as the number of quantization levels decreases?
2. How stable are vessel segmentations and image embeddings after quantization?
3. Are severe DR grades affected more than healthy retinas?

### Method

The study uses a fixed-seed, stratified EyePACS subset from `tanlikesmath/diabetic-retinopathy-resized`, with N images selected per DR grade (`--per-grade`, default 40). EyePACS images are already resized and JPEG-compressed, so the 256-level baseline is the same compressed image before additional quantization, not a pristine source image. Conditions include independent per-channel RGB quantization, green-channel-only quantization, and K-means RGB colour quantization. Pixel-fidelity and segmentation comparisons are measured inside an FOV mask; actual PNG byte counts measure complete encoded files. Green-only MSE/PSNR/SSIM use the green channel alone and must not be compared directly to whole-image RGB metrics; matching RGB green-channel columns are provided for channel-to-channel comparison. Paired per-image Wilcoxon tests use Holm correction. Acceptance thresholds are configurable: SSIM >= 0.95, agreement Dice no lower than 2% below the 256-level baseline, embedding cosine >= 0.95, and (when enabled) classifier quadratic weighted kappa within 5% of baseline.

### Downstream evaluation (proxy)

RAPiD-Twin checkpoints are not present in this repository. Phase 1–3 and Phase 8 were **NOT evaluated**. When those model checkpoints/adapters are unavailable, the study uses classical Frangi/Otsu vessel segmentation and generic ImageNet ResNet-50 embeddings (and optionally a classifier trained on those embeddings). These are proxy-pipeline results and must not be read as RAPiD-Twin performance.

### Results

**TO BE FILLED AFTER REAL RUN.** No result values are reported here until the study has been run on the real EyePACS subset. Generated reports and figures belong under [`results/quantization_study/`](results/quantization_study/).

### How to run

Install the study and embedding dependencies:

```powershell
python -m pip install numpy scipy Pillow scikit-learn matplotlib tqdm torch torchvision
```

After preparing `data/images/` and `data/subset_labels.csv` as described in [`src/quantization_study/README.md`](src/quantization_study/README.md), run from the repository root:

```powershell
python -m src.quantization_study.run --data-dir data --per-grade 40 --seed 42
```

### Limitations

This is a research experiment, not a clinical validation. EyePACS images are pre-compressed and the supplied EyePACS data has no vessel masks. Proxy metrics do not represent RAPiD-Twin behaviour. The early five-image pilot was exploratory only and should not be treated as a representative or powered result.

## API and deployment status

Phase 10 contains embedded templates for FastAPI, Celery, Redis, Docker Compose, and a requirements file. The corresponding generated files were absent in the read-only artifact check, and all Phase 10 cells were unexecuted. No service or container deployment has been verified. The API's stub/random-model fallback must be removed or fail closed before any inference endpoint is exposed.

## Intended use and disclaimer

Research and engineering exploration only. This project is not a medical device, diagnostic system, clinical decision-support tool, or substitute for professional medical assessment. No clinical validation, prospective study, external cohort evaluation, or regulatory review has been established.
