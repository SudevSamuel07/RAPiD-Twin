# Experiments and Results : Evidence Register

All values below are historical notebook outputs or checkpoint metadata, not independently reproduced clinical benchmarks.

## Phase 1 : Segmentation
`DT_V2.ipynb` reports 746 train and 185 validation images; 82,279,544 parameters; baseline validation Dice 0.6935; best fine-tuning validation Dice 0.7836; plain evaluation Dice 0.8139; multi-scale TTA Dice 0.8091. Threshold 0.75 gave Dice 0.8199, precision 0.8093, sensitivity 0.8309. The threshold was selected on the same validation set, so 0.8199 is not an independent test result. TTA did not improve the plain evaluation result.

Checkpoint metadata includes `best_seg_finetune_v4.pt` with stored best_dice 0.78994105 at epoch 77. This cannot be compared directly with notebook evaluation metrics until splits, architecture, threshold, and evaluation protocol are reconciled.

## Phase 2 : Graph/GNN
Historical outputs: 1,599 train graph entries, 185 validation; 930,432 parameters; 80 epochs; best validation NT-Xent 0.0671; embeddings `[1599,256]` and `[185,256]`. Train entries include sampler draws; uniqueness of source images is unproven. NT-Xent is not disease accuracy. Stable patient/source IDs are absent from inspected graph and embedding structures.

## Phase 3 : Retinal encoder
ConvNeXt-Small + FPN; 52,251,744 parameters. Smoke test produced `(2,256)` embeddings and four FPN maps. Historical extraction logs report 3,967 train and 3,967 validation embeddings. This conflicts with the SSL dataset count (2,280) and inherited loader counts. A shape-check cell failed because the object was a dictionary. Current artifact scan found visualization files but did not match expected checkpoint/embedding files.

## Phase 4 : Physiology
Historical combined set: 2,000 windows (138 MIMIC-IV Demo, 1,586 synthetic, 276 VitalDB), 36.7% overall missingness; 1,700/300 split; 60 epochs; best validation reconstruction MSE ~0.01426. Synthetic windows are 79.3% of the combined set. VitalDB channel assignment is heuristic; WESAD fallback may generate synthetic windows; PMData yielded no windows in the recorded download run. Reconstruction loss is not a clinical outcome metric.

## Phase 5 : Fusion
Q-Former parameters 6,594,304; cross-modal self-attention parameters 3,425,792. Smoke tests used random tensors. Saved logs report 60 epochs, best validation loss 0.006966 at epoch 25, fused embeddings `[1600,256]` train and `[185,256]` validation, modality weights averaging ~1/3. The inspected notebook did not contain the training function definition. Row-index alignment does not establish patient matching. Current artifact scan did not find fusion outputs.

## Phase 6 : Temporal twin
Saved synthetic run resumed at epoch 47 and continued through 80; best validation loss 0.0276. Random-input smoke tests and a synthetic 12-visit demo were recorded. Variable-length padding was not masked; final padded position was used for prediction. No real-patient longitudinal validation or calibrated anomaly threshold exists.

## Phase 7 : Disease heads
Saved checkpoint notebook reports seven tasks, 2,577,943 parameters, and historical task metrics. The executed loader explicitly constructs `SyntheticMultiTaskDataset(n_train=5000, seed=42)` and `SyntheticMultiTaskDataset(n_val=1000, seed=99)`. Metrics are synthetic-only, not real-world disease performance. Main notebook has a saved `CORNOrdinalLoss` NameError; checkpoint copy contains more saved outputs. Source/output mismatch exists around checkpoint deletion and resume.

## Phases 8 to 10
- **Biomarkers:** all 10 code cells unexecuted. B1 to B11 are invoked; B12 composite routine is not called. No clinical calibration.
- **Reliability:** all 12 cells unexecuted. Synthetic data and possible random-weight disease-head fallback are in source.
- **API:** all 11 cells unexecuted. No server, Celery worker, Redis, or live inference tested; model loader may fall back to stub/random weights.

## Overall
Strongest execution evidence is in segmentation and graph learning. Later modules have varying historical evidence, synthetic-only experiments, or source-only status. No clinical validation or complete matched-patient pipeline is established.
