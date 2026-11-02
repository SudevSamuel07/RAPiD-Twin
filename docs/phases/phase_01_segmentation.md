# Phase 1 : Retinal Vessel Segmentation

Purpose: generate vessel masks from fundus images for downstream graph extraction and biomarker experiments.

Historical `DT_V2.ipynb` outputs: 746 training images, 185 validation images, 82,279,544 parameters, baseline validation Dice 0.6935, best fine-tuning validation Dice 0.7836, plain evaluation Dice 0.8139, and multi-scale TTA Dice 0.8091. A validation threshold sweep selected 0.75 with Dice 0.8199, precision 0.8093, sensitivity 0.8309. The threshold was selected on the same validation set; this is not an independent test result. TTA did not improve plain evaluation.

Multiple distinct checkpoints exist. V4 stores best_dice 0.78994105 at epoch 77, but checkpoint metadata alone does not establish a comparable best model. No clinical validation.
