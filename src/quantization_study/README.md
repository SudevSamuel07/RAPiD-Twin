# RAPiD-Twin Pixel Quantization Study

## Objective

Measure how reduced pixel-intensity levels affect retinal fundus image fidelity. The study compares the original 8-bit RGB image (256 levels per channel) with per-channel RGB quantization, green-channel-only quantization, and K-means colour quantization. It reports per-image results, grade-wise summaries, paired statistical tests, and visual comparisons.

The FOV is estimated from image intensity using thresholding, morphological closing, hole filling, and largest-component selection. All fidelity metrics use only pixels inside that original-image FOV. The sample is selected independently within each DR grade (up to 40 images per grade by default).

## Setup

Core dependencies used by the study are NumPy, SciPy, Pillow, scikit-learn, matplotlib, and tqdm. They are available in the currently selected workspace environment. For a fresh environment:

```powershell
python -m pip install numpy scipy Pillow scikit-learn matplotlib tqdm
```

The optional `--clahe` mode follows the repo's green-channel preprocessing and requires OpenCV:

```powershell
python -m pip install opencv-python-headless
```

The downstream embedding proxy requires PyTorch and torchvision. The optional classifier uses scikit-learn (already included in the core dependencies). Use mutually compatible PyTorch/torchvision versions for the current machine:

```powershell
python -m pip install torch torchvision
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

Set the sample size per grade with `--per-grade N` (default `40`). `--max-images N` remains available as a legacy total-size override and disables per-grade sampling.

For the KaggleHub dataset currently copied into this project:

```powershell
python -m src.quantization_study.run --data-dir datasets/diabetic-retinopathy-resized --levels 256 128 64 32 16 8 4 2
```

K-means defaults to `64 32 16 8 4` clusters. Configure it with `--kmeans-levels`. `--seed` controls stratified sampling, visual sampling, classifier splitting, and K-means initialization. The green-only sweep always includes 8 levels, even when a custom `--levels` list omits 8. `--clahe` adds CLAHE-before-quantization conditions.

Add `--train-classifier` to train a logistic DR-grade classifier on frozen ImageNet ResNet-50 features from the 256-level images. The fixed-seed, grade-stratified validation partition is then evaluated at each quantization level without retraining the classifier.

An optional DRIVE/CHASE-style run can point directly at its dataset root:

```powershell
python -m src.quantization_study.run --data-dir data_drive
```

## Outputs

All outputs are written to `results/quantization_study/` by default; change this with `--results-dir`.

- `metrics.csv`: one row per image and quantization condition. `green_only_*` fields measure original green against quantized green for `uniform_green`; `rgb_green_channel_*` fields measure original green against the green plane of the RGB-quantized result. Both are single-channel comparisons. `green_only_png_size_kb` encodes that green plane as an 8-bit grayscale PNG.
- `summary_statistics.csv`: count, mean, sample standard deviation, and median by method/level, overall and by DR grade.
- `paired_wilcoxon_holm.csv`: paired, two-sided Wilcoxon signed-rank tests against the per-image 256-level baseline, with Holm correction within metric and scope. Non-finite or unavailable pairs are omitted.
- `minimum_acceptable_levels.csv`, `results_summary.csv`, and `results_summary.md`: lowest tested levels meeting SSIM >= 0.95, segmentation agreement Dice within 2% of the paired baseline, embedding cosine >= 0.95, and (when enabled) classifier quadratic weighted kappa within 5% of the baseline. Reports include overall and DR-grade rows. Classifier kappa is cohort-level and is marked not applicable within an individual grade.
- `run_summary.json`: dataset paths/counts, grade counts, overlap note, low-quality counts, phase status, configuration, and output locations.
- `figures/image_grid_*.png`: original and representative quantized variants with PSNR/SSIM titles.
- `figures/zoom_*.png`: heuristic optic-disc and fine-structure crops.
- `figures/difference_maps_*.png`: FOV-restricted difference maps at 16, 8, and 4 RGB levels where configured.
- `figures/green_histogram_*.png`: original and quantized green-channel histograms inside FOV.
- `figures/average_metrics_vs_levels.png`: means with standard-deviation error bars for fidelity, segmentation, graph, embedding, and storage metrics where available.
- `figures/grade_*_vs_levels.png`: agreement and embedding curves by DR grade where available.
- `figures/minimum_acceptable_levels.png`: summary table by phase and grade.

Low-quality, very dark, blurred, and empty-FOV images are retained in `metrics.csv` with `low_quality=True`; empty-FOV image metrics are blank. Unreadable images are logged and retained as low-quality rows rather than terminating the run.

## Metric Definitions

- **MSE:** mean squared 8-bit intensity error. The general `mse` averages all three RGB channel errors; `green_only_mse` and `rgb_green_channel_mse` average only the source-green versus output-green squared error.
- **PSNR:** `10 * log10(255^2 / MSE)` in dB. It is infinite for identical input/output. Green-channel PSNR uses that channel's MSE only.
- **SSIM:** average local structural similarity over 7-by-7 windows (smaller odd windows for small images), with windows and averaging restricted to the original FOV. RGB SSIM averages channel-wise local SSIM; green-channel SSIM is computed on 2D green arrays.
- **Entropy:** mean Shannon entropy in bits across the three quantized RGB channels, using FOV pixels.
- **Theoretical storage:** ideal payload in KiB for FOV pixels at the condition's estimated bits per pixel; it is not an encoded file size.
- **PNG size:** actual encoded PNG byte count in KiB for the full RGB output. `green_only_png_size_kb` is the actual PNG byte count of the grayscale green plane, not a three-channel PNG.
- **Segmentation agreement Dice/IoU:** overlap between the Frangi/Otsu vessel masks from a quantized image and its own 256-level image, restricted to the original FOV. To bound runtime, images larger than 384 pixels on either side are resized for filtering and the resulting mask is mapped back to source size. This is a classical proxy, not the RAPiD-Twin segmentation model.
- **Ground-truth Dice/IoU:** overlap between a Frangi/Otsu mask and a matched ground-truth mask, when available.
- **Embedding cosine:** cosine similarity between global-average-pooled ImageNet-pretrained ResNet-50 features for the quantized image and its 256-level image. It measures generic feature stability, not a RAPiD-Twin retinal embedding.
- **Classifier accuracy / quadratic weighted kappa:** validation-set DR-grade performance for a classifier trained once on 256-level ResNet-50 features. The quantized validation images are evaluated without retraining. Kappa is an aggregate cohort statistic.
- **Paired Wilcoxon and Holm correction:** compares paired finite per-image values to each image's 256-level baseline; Holm controls family-wise error within metric and scope across tested levels/conditions.

## Phase Integration Status

The study searches documented checkpoint directories for known RAPiD-Twin weights. The inspected checkout has no checkpoint files or importable inference adapters, so downstream measurements use the clearly logged classical segmentation and ResNet-50 proxies. Proxy results are never labeled as RAPiD-Twin performance. If weights are present without compatible inference adapters, the runner logs that limitation; importing/executing notebook cells is intentionally not attempted. The proxy does not provide RAPiD-Twin graph or biomarker measurements.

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
- The prior five-image result was a pilot, not a powered or representative evaluation. The current default samples up to 40 images per DR grade.
- EyePACS images are pre-compressed JPEGs and lack vessel masks in the supplied KaggleHub layout; the 256-level baseline cannot restore lost source detail.
- Results depend on the available checkpoints and dataset subset.
- Proxy segmentation and ImageNet embedding/classifier results do not represent RAPiD-Twin performance. ResNet-50 weights and ImageNet features are generic, not retinally fine-tuned RAPiD-Twin checkpoints.
- In this checkout, RAPiD-Twin checkpoints and importable model adapters are absent; Phase 8 functions are notebook-only and unexecuted. Graph and biomarker metrics are not synthesized.
- The FOV and quality checks are image-processing heuristics, and optic-disc/fine-vessel crop selection is heuristic.
- Frangi/Otsu segmentation is a classical, parameter-dependent proxy and is not equivalent to the repository's learned segmentation model.
- PNG size is a format-specific measured file size, not a deployment-compression benchmark. Theoretical storage estimates exclude container metadata except for the K-means palette estimate.
- Dataset terms and citation requirements must be verified before redistributing data or publishing derived artifacts.
