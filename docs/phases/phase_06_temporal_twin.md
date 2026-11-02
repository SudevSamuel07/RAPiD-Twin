# Phase 6 : Temporal Twin

Intended input `(B,T,256)` and outputs health state `(B,256)`, seven quantiles, and anomaly score. Components include variable selection, gated residual networks, Transformer/LSTM, state tracker, and optional Redis.

Historical synthetic run resumed at epoch 47 and continued to 80; best validation loss 0.0276. Random-input smoke tests and synthetic 12-visit demo recorded. No real patient longitudinal data. Variable-length padding was not masked and the last padded position was used. Quantile ordering is unconstrained; anomaly score is uncalibrated; Redis production integration untested.
