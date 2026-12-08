# RAPiD-Twin Pixel Quantization Study

## Objective

Measure how reduced pixel-intensity levels affect retinal fundus image fidelity. The study compares the original 8-bit RGB image (256 levels per channel) with per-channel RGB quantization, green-channel-only quantization, and K-means colour quantization. It reports per-image results, grade-wise summaries, paired statistical tests, and visual comparisons.

The FOV is estimated once from each original image: pixels with a maximum RGB value above `--fov-threshold` (default `5`) are closed with a disk-shaped structuring element whose radius is `max(1, min(15, min(image_height, image_width) // 100))`, holes are filled, and the largest connected component is retained. Pixel-fidelity metrics, Frangi segmentation, and ResNet inputs are restricted to this original-image FOV, so quantization does not change the evaluation region. Uniform quantizers operate on the full image; K-means changes FOV pixels only. Actual PNG byte counts use the complete encoded image or channel plane, including pixels outside the FOV; they measure file size, not in-FOV fidelity. By default, the study selects up to 40 images independently within each DR grade.

## Quantization Methods and Levels

“Levels” means the number of allowed reconstructed intensity values across the 8-bit range 0–255; it does not mean bits per channel. A level count `L` is valid only for `2 <= L <= 256`. The default uniform levels are `256 128 64 32 16 8 4 2`. Repeated level values are removed while retaining their first-seen order.

For uniform quantization, each input intensity `v` is mapped to the nearest of `L` evenly spaced values:

```text
index          = round(v * (L - 1) / 255)
reconstructed  = round(index * 255 / (L - 1))
```

The implementation uses NumPy's round-to-nearest behavior and stores reconstructed values as 8-bit integers. At 256 levels the transform is an identity. At lower levels, the endpoint values 0 and 255 remain representable.

The study has three distinct methods:

- **`uniform_rgb`**: quantizes red, green, and blue independently using the formula above. The full RGB image is compared with the original for `mse`, `psnr`, and `ssim`.
- **`uniform_green`**: quantizes only green; red and blue remain unchanged in the RGB image used for visualization and the general RGB metrics. Its `green_only_mse`, `green_only_psnr`, and `green_only_ssim` compare only original green pixels with quantized green pixels. A green-only 8-level condition is always included, even if a custom `--levels` list omits 8. The `green_only_png_size_kb` value measures the encoded single-channel grayscale green plane, not the three-channel visualization image.
- **`kmeans_rgb`**: uses the level value as the requested number of RGB colour clusters, not as the number of levels independently allowed in each channel. It fits scikit-learn `MiniBatchKMeans` on FOV RGB pixels, samples at most 20,000 fitting pixels with a fixed seed when needed, then assigns FOV pixels to their nearest cluster centre. The implementation uses `n_init=3`, `max_iter=100`, and a batch size of `max(256, min(4096, clusters * 8))`. Pixels outside the FOV remain unchanged. The actual cluster count is reduced when fewer unique FOV colours exist; if fewer than two unique colours exist, the source is returned unchanged. Defaults are `64 32 16 8 4`, configured with `--kmeans-levels`.

Each image also receives a separate `baseline` row containing the unchanged 256-level source. A 256-level `uniform_rgb` or `uniform_green` transform is an identity; `kmeans_rgb` at 256 clusters is still a fitted colour codebook and is not guaranteed to be an identity transform. An `image_id` relative to the selected images directory identifies the same image across conditions and avoids filename collisions in paired tests.

The `rgb_green_channel_mse`, `rgb_green_channel_psnr`, and `rgb_green_channel_ssim` fields provide the matching single-channel comparison for the green plane of RGB-quantized output. They are populated for RGB/K-means conditions (and the baseline), while `green_only_*` fidelity fields are populated for green-only conditions (and the baseline). This makes green-channel fidelity comparable without including red/blue differences.

`--clahe` adds separate CLAHE-before-quantization conditions for each configured method and level. CLAHE is applied to the input green channel only (default clip limit `2.0`, tile grid `8 x 8`); the selected quantizer then runs as usual. These variants are measured against the unmodified original, so their fidelity scores include both the CLAHE transformation and quantization. CLAHE requires OpenCV.

The theoretical storage estimate is intentionally different from actual PNG compression. Its estimated bits per pixel are:

```text
uniform_rgb:   3 * log2(levels)
uniform_green: 16 + log2(levels)               # two unchanged 8-bit channels + green
kmeans_rgb:    ceil(log2(clusters)) + (clusters * 3 * 8 / FOV_pixel_count)
```

The K-means estimate includes an idealized RGB palette. It uses the requested cluster count, even if fitting reduced the effective number of clusters. `storage_kb` multiplies this estimate by the number of FOV pixels; it excludes PNG/container overhead and is not a measured file size. `png_size_kb` is the actual in-memory encoded PNG size for the full RGB image, and `green_only_png_size_kb` is the actual grayscale PNG size for the complete green plane. Neither actual PNG size is restricted to the FOV.

The uniform green method's general RGB metrics should not be mistaken for green-only fidelity: its red and blue planes are preserved, so the 3-channel MSE/PSNR/SSIM mainly reflect the green-plane change diluted across three channels. Use `green_only_*` to measure the quantized channel itself, or `rgb_green_channel_*` to compare green-channel changes between RGB methods. K-means cluster counts are also not directly equivalent to uniform per-channel levels.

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

data_drive/
  images/*                 # DRIVE/CHASE images
  masks/*                  # optional matched vessel masks
```

The EyePACS subset uses `data/images/` and `data/subset_labels.csv`; the CSV columns are `image` (filename or stem) and `level` (DR grade 0–4). Mask-only sets such as DRIVE/CHASE are also accepted through `--data-dir` when they contain `images/` and `masks/`; DR grades are left blank and vessel masks are matched by filename stem (including common `_manual1`, `_1stho`, or `_mask` suffixes). Standard DRIVE test files like `01_test.tif` match manual annotations like `01_manual1.gif`. Image extensions supported by the loader are BMP, JPEG, PNG, TIFF; masks also support GIF. The downloaded KaggleHub dataset layout is detected automatically as well:

```text
<dataset-root>/
  resized_train/resized_train/*.jpeg
  resized_train_cropped/resized_train_cropped/*.jpeg
  trainLabels.csv
  trainLabels_cropped.csv
```

The KaggleHub copy is already resized/cropped and JPEG-compressed. Its 256-level version is therefore the study baseline, not a pristine original. If labels or masks are placed in nonstandard paths, pass `--images-dir`, `--labels-file`, or `--masks-dir` relative to `--data-dir` (absolute paths are accepted too). When no explicit mask directory is supplied, the loader also checks common `data_drive/masks` and `data_drive/1st_manual` locations.

## Run

From the repository root:

```powershell
python -m src.quantization_study.run --data-dir data --per-grade 40 --seed 42
```

Set the sample size per grade with `--per-grade N` (default `40`); each grade contributes up to N records, or all records if it has fewer than N. Sampling is reproducible with `--seed`. `--max-images N` remains available as a legacy total-size override and disables the per-grade cap in favor of an approximately stratified total sample. Ungraded records, when present, are sampled as one group.

For the KaggleHub dataset currently copied into this project:

```powershell
python -m src.quantization_study.run --data-dir datasets/diabetic-retinopathy-resized --levels 256 128 64 32 16 8 4 2
```

`--levels` configures the uniform RGB and green-only sweeps; `--kmeans-levels` configures K-means cluster counts. `--seed` controls stratified sampling, visual sampling, classifier splitting, and deterministic K-means initialization (each image/condition receives a derived seed). The green-only sweep always includes 8 levels, even when a custom `--levels` list omits 8. `--clahe` adds CLAHE-before-quantization conditions. The CLI also exposes `--fov-threshold`, `--dark-threshold` (default mean intensity 15), and `--blur-threshold` (default Laplacian variance 5) for the FOV and quality heuristics, plus `--visual-samples` to control how many images receive detailed figures. These quality flags only annotate images; they do not exclude them.

Add `--train-classifier` to train a logistic-regression DR-grade classifier on frozen ImageNet ResNet-50 features from the 256-level images. The fixed-seed, grade-stratified 80/20 train/validation split is then evaluated at each quantization condition without retraining the classifier. Grades with fewer than two selected samples are excluded; the remaining data must also be large enough for scikit-learn to form a stratified split. This option requires the pretrained ResNet proxy to load successfully.

An optional DRIVE/CHASE-style run can point directly at its dataset root:

```powershell
python -m src.quantization_study.run --data-dir data_drive --per-grade 40 --seed 42
```

For complete CLI acceptance-threshold options, the defaults are `--ssim-threshold 0.95`, `--agreement-drop 0.02`, `--embedding-cosine-threshold 0.95`, and `--classifier-kappa-tolerance 0.05`. The first three require a minimum metric value or maximum allowed agreement loss; classifier kappa must remain within the configured relative tolerance of its 256-level baseline. The applicable criteria are emitted even when a proxy metric is unavailable, with an explicit status.

## Outputs

All outputs are written to `results/quantization_study/` by default; change this with `--results-dir`.

- `metrics.csv`: one row per image and quantization condition. The full column reference is below. Proxy metrics are identified by their source columns.
- `summary_statistics.csv`: count, mean, sample standard deviation, and median by method/level, overall and by DR grade.
- `paired_wilcoxon_holm.csv`: paired, two-sided Wilcoxon signed-rank tests against the per-image 256-level baseline for MSE/SSIM, applicable green-channel MSE/SSIM, segmentation agreement Dice/IoU, embedding cosine, and per-image classifier correctness. Holm correction is applied within metric and scope across methods/levels. Non-finite or unavailable pairs are omitted; tests with fewer than two pairs are marked skipped.
- `minimum_acceptable_levels.csv`, `results_summary.csv`, and `results_summary.md`: lowest tested levels meeting SSIM >= 0.95, mean segmentation agreement Dice >= 98% of its paired baseline, embedding cosine >= 0.95, and (when enabled) classifier quadratic weighted kappa within 5% relative to the baseline. Reports include overall and DR-grade rows. Classifier kappa is cohort-level and is marked not applicable within an individual grade.
- `run_summary.json`: dataset paths/counts, grade counts, overlap note, low-quality counts, phase status, configuration, and output locations.
- `figures/image_grid_*.png`: original and representative quantized variants with PSNR/SSIM titles.
- `figures/zoom_*.png`: heuristic optic-disc and fine-structure crops.
- `figures/difference_maps_*.png`: FOV-restricted difference maps at 16, 8, and 4 RGB levels where configured.
- `figures/green_histogram_*.png`: original and quantized green-channel histograms inside FOV.
- `figures/average_metrics_vs_levels.png`: means with standard-deviation error bars for fidelity, segmentation, graph, embedding, and storage metrics where available.
- `figures/grade_*_vs_levels.png`: agreement and embedding curves by DR grade where available.
- `figures/minimum_acceptable_levels.png`: summary table by phase and grade.

Low-quality, very dark, blurred, and empty-FOV images are retained in `metrics.csv` with `low_quality=True`; quality flags do not remove an image from the sample. Empty-FOV fidelity and downstream segmentation metrics are non-finite, theoretical storage is zero, and actual PNG sizes can still be reported. Unreadable images are logged and retained as low-quality rows with blank metrics rather than terminating the run.

### `metrics.csv` column reference

| Column | Meaning |
|---|---|
| `image_name` | Source image filename. |
| `image_id` | Relative image path under the selected image directory; stable pairing key, including subdirectories. |
| `dr_grade` | DR grade 0–4, or blank for ungraded data such as DRIVE. |
| `low_quality` | Boolean quality flag; flagged records remain in the analysis. |
| `method` | `baseline`, `uniform_rgb`, `uniform_green`, `kmeans_rgb`, or the corresponding `_clahe` condition. |
| `levels` | Uniform reconstructed intensity-value count or requested K-means cluster count; baseline is 256. |
| `bits_per_pixel` | Theoretical payload bits per pixel used for the storage estimate. |
| `mse` | Mean squared RGB error over FOV pixels and channels. |
| `psnr` | RGB PSNR in dB from `mse`; infinity for identical images. |
| `ssim` | Mean RGB structural similarity over the FOV. |
| `green_only_mse` | Green-plane MSE; populated for baseline and `uniform_green` conditions. |
| `green_only_psnr` | Green-plane PSNR in dB; populated for baseline and `uniform_green` conditions. |
| `green_only_ssim` | Green-plane SSIM; populated for baseline and `uniform_green` conditions. |
| `green_only_png_size_kb` | Encoded PNG size, KiB, of the full-size grayscale green plane for this row. |
| `rgb_green_channel_mse` | MSE between source green and the green plane of RGB/K-means output; populated for baseline and RGB/K-means conditions. |
| `rgb_green_channel_psnr` | Corresponding single-channel PSNR in dB. |
| `rgb_green_channel_ssim` | Corresponding single-channel SSIM. |
| `entropy` | Mean Shannon entropy (bits) across the three output RGB channels inside the FOV. |
| `storage_kb` | Estimated ideal payload KiB for FOV pixels; not a measured PNG size. |
| `png_size_kb` | Actual encoded full RGB PNG size in KiB; includes the whole image, not only FOV pixels. |
| `seg_agreement_dice` | **Proxy:** Dice agreement between the quantized Frangi/Otsu vessel mask and the 256-level Frangi/Otsu mask. |
| `seg_agreement_iou` | **Proxy:** IoU agreement between those two vessel masks. |
| `seg_dice_gt` | **Proxy:** Frangi/Otsu mask Dice against a matched ground-truth mask, when available. |
| `seg_iou_gt` | **Proxy:** Frangi/Otsu mask IoU against a matched ground-truth mask, when available. |
| `seg_sensitivity` | Reserved for model-derived sensitivity; blank in the proxy study. |
| `seg_specificity` | Reserved for model-derived specificity; blank in the proxy study. |
| `graph_nodes` | RAPiD-Twin graph metric; blank because Phase 2 was not evaluated. |
| `graph_edges` | RAPiD-Twin graph metric; blank because Phase 2 was not evaluated. |
| `vessel_length` | RAPiD-Twin graph metric; blank because Phase 2 was not evaluated. |
| `gnn_cosine` | RAPiD-Twin GNN embedding metric; blank because Phase 2 was not evaluated. |
| `encoder_cosine` | **Proxy alias:** same ResNet-50 embedding cosine as `embedding_cosine`; retained for schema compatibility. |
| `embedding_cosine` | **Proxy:** cosine similarity between FOV-masked ImageNet ResNet-50 features for the quantized and 256-level image. |
| `classifier_accuracy` | **Proxy:** per-validation-image correctness (`1` or `0`) for the classifier trained on 256-level proxy features; blank when not enabled or not a validation image. |
| `classifier_kappa` | **Proxy:** cohort quadratic weighted kappa for that condition, repeated on validation rows; blank when classifier is not run. |
| `segmentation_source` | Source label for segmentation fields; `proxy_frangi_otsu`. |
| `embedding_source` | `proxy_imagenet_resnet50` when available, otherwise `unavailable`. |
| `classifier_source` | `proxy_resnet50_logistic_regression` on evaluated validation rows; otherwise `not_run`. |
| `biomarker_rel_error` | RAPiD-Twin biomarker metric; blank because Phase 8 was not evaluated. |

### Other CSV column references

- **`summary_statistics.csv`**: `scope` (overall or grade), `dr_grade`, `method`, `levels`, `metric`, `count` (finite observations), `mean`, `std` (sample standard deviation), and `median`. Classifier kappa is an aggregate value, so its standard deviation is blank and it is not presented as a per-grade statistic.
- **`paired_wilcoxon_holm.csv`**: `scope` (`all` or `grade`), `dr_grade`, `method`, `levels`, and `metric` identify the comparison; `n_pairs` is the matched finite pair count; `p_value` is the raw two-sided Wilcoxon result; `p_holm` is the adjusted result; `status` explains tested or skipped comparisons.
- **`minimum_acceptable_levels.csv` and `results_summary.csv`**: `phase` names the criterion; `scope` (`all` or `grade`) and `dr_grade` identify the group; `method` and `metric` identify the tested condition; `minimum_levels` is the lowest passing level; `threshold` records its rule; `mean_at_minimum` gives the mean at that level; `status` distinguishes pass, no passing level, unavailable metrics, or grade-inapplicable classifier kappa. `results_summary.md` presents the same fields as a Markdown table.

## Metric Definitions

- **MSE:** mean squared 8-bit intensity error over FOV pixels and channels. The general `mse` averages all three RGB channel errors; `green_only_mse` and `rgb_green_channel_mse` average only original-green versus output-green squared error.
- **PSNR:** `10 * log10(255^2 / MSE)` in dB, using the corresponding RGB or single-channel MSE. It is infinite for identical input/output. Non-finite values are omitted from finite-value summaries and paired tests.
- **SSIM:** local structural similarity using a 7-by-7 uniform window (reduced to the largest suitable odd window for small images). Window statistics weight only pixels inside the original FOV, and SSIM is averaged at FOV locations. RGB SSIM averages the channel-wise scores; green-channel SSIM is computed from 2D green arrays only.
- **Entropy:** mean Shannon entropy in bits across the three quantized RGB channels, using FOV pixels.
- **Theoretical storage:** ideal payload in KiB for FOV pixels at the condition's estimated bits per pixel; it is not an encoded file size.
- **PNG size:** actual encoded PNG byte count divided by 1024 for the full RGB output. `green_only_png_size_kb` is the actual PNG byte count of the full-size grayscale green plane, not a three-channel PNG.
- **Segmentation agreement Dice/IoU:** overlap between the Frangi/Otsu vessel masks from a quantized image and its own 256-level image, restricted to the original FOV. The proxy inverts green intensities to emphasize dark vessels, computes Hessian-based Frangi vesselness at scales 1, 2, and 3 (alpha/beta `0.5`), and applies a 256-bin Otsu threshold to FOV responses. To bound runtime, images larger than 384 pixels on either side are resized for filtering and the resulting mask is mapped back to source size. If both masks are empty, agreement is defined as 1; an empty FOV produces non-finite metrics. This is a classical proxy, not the RAPiD-Twin segmentation model.
- **Ground-truth Dice/IoU:** overlap between a Frangi/Otsu output mask and a matched mask converted to grayscale (`> 0` is foreground), resized with nearest-neighbor interpolation if needed, and restricted to the original FOV. The loader recognizes the configured masks directory and common `data_drive/masks` or `data_drive/1st_manual` locations.
- **Embedding cosine:** cosine similarity between 2048-dimensional global-average-pooled ImageNet-pretrained ResNet-50 features for the quantized image and its 256-level image. Pixels outside the original FOV are zeroed before resizing each RGB input to 224 x 224; the resized mask is applied again after normalization with ImageNet channel means and standard deviations. It measures generic feature stability, not a RAPiD-Twin retinal embedding. Missing/incompatible torch/torchvision or unavailable pretrained weights are logged; embedding metrics are then unavailable while image-fidelity and segmentation measurements continue.
- **Classifier accuracy / quadratic weighted kappa:** validation-set DR-grade performance for a logistic-regression classifier (`max_iter=1000`, balanced class weights) trained once on frozen 256-level ResNet-50 features. The sample is split train/validation with a fixed seed and stratified by grade; the validation fraction is 20%. Grades with fewer than two available images are excluded from classifier fitting; the remaining data must also be large enough for stratification. The quantized validation images are evaluated without retraining. Accuracy is represented per validation image as correct/incorrect; kappa is an aggregate cohort statistic, so a grade-specific kappa is not defined. For the summary criterion, kappa must remain within 5% relative to the 256-level baseline. Its standard deviation is left blank in per-image summary statistics because kappa is a cohort-level value, not a set of independent per-image values.
- **Paired Wilcoxon and Holm correction:** compares the listed paired finite per-image values to each image's 256-level baseline using a two-sided signed-rank test. All-zero differences have p-value 1.0; fewer than two finite pairs or a non-finite test result are not tested. Holm controls family-wise error across methods/levels for each metric and scope (overall or one grade). PSNR is not tested because the identical 256-level baseline has infinite PSNR; file sizes and entropy are descriptive, not paired fidelity outcomes.

## Phase Integration Status

The study searches `Digital Twin/checkpoint/`, `checkpoints/`, and `Digital twin/checkpoint/` for the known segmentation (`best_seg_model.pt`, `swa_finetune_sota.pt`) and retinal-encoder (`retinal_encoder_best.pt`) weights. The inspected checkout has no checkpoint files or importable inference adapters, so Phase 1–3 and Phase 8 were **NOT evaluated**; downstream measurements use the clearly logged classical segmentation and ResNet-50 proxies. Proxy results are never labeled as RAPiD-Twin performance. If weights are present without compatible inference adapters, the runner logs that limitation; importing/executing notebook cells is intentionally not attempted. The proxy does not provide RAPiD-Twin graph or biomarker measurements.

No patient/source IDs or split manifest were found for the EyePACS copy. The detected `trainLabels.csv` belongs to a training partition, so any overlap with upstream model training cannot be ruled out. The results are descriptive for the supplied subset and are not an independent clinical test.

## Observations

Use this template when recording conclusions:

```text
Dataset/version and subset:
Number of images and DR-grade counts:
FOV and low-quality image counts:
Quantization conditions and CLAHE setting:
Green-only and RGB-green-channel PSNR/SSIM/MSE:
Lowest level meeting SSIM >= 0.95 (overall/by grade):
Lowest level meeting agreement-Dice criterion (overall/by grade):
Lowest level meeting embedding-cosine criterion (overall/by grade):
Classifier train/validation counts, accuracy, and quadratic weighted kappa (if enabled):
Paired-test results and Holm-adjusted p-values:
Observed grade-specific differences:
Proxy vs. RAPiD-Twin inference source, unavailable checkpoints, and remaining overlap concerns:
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
