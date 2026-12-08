# RAPiD-Twin Pixel Quantization Study

## Objective

Measure how reduced pixel-intensity levels affect retinal fundus image fidelity. The study compares the original 8-bit RGB image (256 levels per channel) with per-channel RGB quantization, green-channel-only quantization, and K-means colour quantization. It reports per-image results, grade-wise summaries, paired statistical tests, and visual comparisons.

The FOV is estimated from image intensity using thresholding, morphological closing, hole filling, and largest-component selection. MSE, PSNR, SSIM, and entropy are computed only over pixels inside that original-image FOV. Theoretical storage payload is estimated for FOV pixels; actual PNG size is the encoded full RGB image.

## Setup

Core dependencies used by the study are NumPy, SciPy, Pillow, scikit-learn, matplotlib, and tqdm. They are available in the currently selected workspace environment. For a fresh environment:

```powershell
python -m pip install numpy scipy Pillow scikit-learn matplotlib tqdm
```

The optional `--clahe` mode follows the repo's green-channel preprocessing and requires OpenCV:

```powershell
python -m pip install opencv-python-headless
```

## Dataset Layout

The requested stratified subset layout is supported:

```text
data/
  images/*.jpeg
  subset_labels.csv        # columns: image, level
  masks/                   # optional vessel masks matched by image stem
```

Mask-only sets such as DRIVE/CHASE are also accepted through `--data-dir` when they contain `images/` and `masks/`; DR grades are left blank. The downloaded KaggleHub dataset layout is detected automatically as well:

```text
<dataset-root>/
  resized_train/resized_train/*.jpeg
  resized_train_cropped/resized_train_cropped/*.jpeg
  trainLabels.csv
  trainLabels_cropped.csv
```

The KaggleHub copy is already resized/cropped and JPEG-compressed. Its 256-level version is therefore the study baseline, not a pristine original. If labels or masks are placed in nonstandard paths, pass `--images-dir`, `--labels-file`, or `--masks-dir` relative to `--data-dir` (absolute paths are accepted too).

## Run

From the repository root:

```powershell
python -m src.quantization_study.run --data-dir data --levels 256 128 64 32 16 8 4 2
```

For the KaggleHub dataset currently copied into this project:

```powershell
python -m src.quantization_study.run --data-dir datasets/diabetic-retinopathy-resized --levels 256 128 64 32 16 8 4 2
```

K-means defaults to `64 32 16 8 4` clusters. Configure it with `--kmeans-levels`. `--max-images N` selects a deterministic, approximately grade-stratified subset; omit it to process every matched image. `--seed` controls subset selection, visual sampling, and K-means initialization. `--clahe` adds CLAHE-before-quantization conditions.

An optional DRIVE/CHASE-style run can point directly at its dataset root:

```powershell
python -m src.quantization_study.run --data-dir data_drive
```

## Outputs

All outputs are written to `results/quantization_study/` by default; change this with `--results-dir`.

- `metrics.csv`: one row per image and quantization condition, with the requested schema. Model-dependent columns are blank when the relevant phase is unavailable.
- `summary_statistics.csv`: count, mean, standard deviation, and median by method/level, overall and by DR grade.
- `paired_wilcoxon_holm.csv`: paired tests against the per-image 256-level baseline for segmentation agreement and available embedding similarities, with Holm correction. Tests are explicitly marked as skipped if the model metrics or enough pairs are unavailable.
- `minimum_acceptable_levels.csv`: minimum tested level passing the configured 2% agreement-Dice and 0.95 embedding-cosine criteria, overall and by grade; unavailable phases are identified.
- `run_summary.json`: dataset paths/counts, grade counts, overlap note, low-quality counts, phase status, configuration, and output locations.
- `figures/image_grid_*.png`: original and representative quantized variants with PSNR/SSIM titles.
- `figures/zoom_*.png`: heuristic optic-disc and fine-structure crops.
- `figures/difference_maps_*.png`: FOV-restricted difference maps at 16, 8, and 4 RGB levels where configured.
- `figures/green_histogram_*.png`: original and quantized green-channel histograms inside FOV.
- `figures/average_metrics_vs_levels.png`: means with standard-deviation error bars for fidelity, segmentation, graph, embedding, and storage metrics where available.
- `figures/grade_*_vs_levels.png`: agreement and embedding curves by DR grade where available.
- `figures/minimum_acceptable_levels.png`: summary table by phase and grade.

Low-quality, very dark, blurred, and empty-FOV images are retained in `metrics.csv` with `low_quality=True`; empty-FOV image metrics are blank. Unreadable images are logged and retained as low-quality rows rather than terminating the run.

## Phase Integration Status

The study does not execute notebook cells or copy their models. In the inspected checkout, Phase 1 `AttentionUNet`, Phase 2 graph extraction/GNN, Phase 3 `RetinalStructureEncoder`, and Phase 8 `BiomarkerExtractor` are defined inside notebooks rather than importable source modules. Their checkpoints are not present. The study logs this and continues with fidelity analysis; segmentation, graph, embedding, biomarker, and corresponding overlays remain unavailable until importable adapters and compatible checkpoints are added.

No patient/source IDs or split manifest were found for the EyePACS copy. The detected `trainLabels.csv` belongs to a training partition, so any overlap with upstream model training cannot be ruled out. The results are descriptive for the supplied subset and are not an independent clinical test.

## Observations

Use this template when recording conclusions:

```text
Dataset/version and subset:
Number of images and DR-grade counts:
FOV and low-quality image counts:
Quantization conditions and CLAHE setting:
Lowest level meeting agreement-Dice criterion (overall/by grade):
Lowest level meeting embedding-cosine criterion (overall/by grade):
Paired-test results and Holm-adjusted p-values:
Observed grade-specific differences:
Unavailable phases/checkpoints and remaining overlap concerns:
```

## Limitations

- This is a research experiment, not a clinical validation.
- EyePACS images are pre-compressed and lack vessel masks in the supplied KaggleHub layout.
- Results depend on the available checkpoints and dataset subset.
- In this checkout, Phase 1–3 checkpoints and importable model code are absent; Phase 8 functions are notebook-only and unexecuted. Those downstream metrics are skipped rather than inferred from synthetic outputs.
- The FOV and quality checks are image-processing heuristics, and optic-disc/fine-vessel crop selection is heuristic.
- PNG size is a format-specific measured file size, not a deployment-compression benchmark. Theoretical storage estimates exclude container metadata except for the K-means palette estimate.
- Dataset terms and citation requirements must be verified before redistributing data or publishing derived artifacts.
