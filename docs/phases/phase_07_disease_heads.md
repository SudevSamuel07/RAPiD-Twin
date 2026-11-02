# Phase 7 : Multi-task Disease Heads

Seven heads: DR, glaucoma, AMD, RVO, diabetes, hypertension, cardiovascular risk. Model parameter count 2,577,943. Saved checkpoint notebook reports training through epoch 28 and historical task/calibration metrics.

The executed loader explicitly uses `SyntheticMultiTaskDataset(n_train=5000, seed=42)` and `SyntheticMultiTaskDataset(n_val=1000, seed=99)`. Metrics are synthetic-only, not real-world disease performance. Main notebook has a saved `CORNOrdinalLoss` NameError; checkpoint copy has more outputs but identical code. Source/output mismatch exists around checkpoint deletion/resume. No current Phase 7 checkpoint matched.
