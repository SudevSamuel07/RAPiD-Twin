# Phase 4 : Physiology Encoder

Architecture: 168 hourly steps × 8 channels; missingness indicators; 128-D channel projection; Time2Vec16; three TCN blocks (dilations 1,2,4); four-layer, four-head Transformer; CLS token; 256-D physiology embedding; reconstruction output `(B,168,8)`. Reported 1,227,560 trainable parameters.

Historical combined dataset: 2,000 windows (138 MIMIC-IV Demo, 1,586 synthetic, 276 VitalDB), 36.7% missingness; 1,700/300 split; 60 epochs; best validation reconstruction MSE ~0.01426. Synthetic windows are 79.3%. VitalDB channel mapping is heuristic; WESAD fallback may synthesize data; PMData yielded no windows in the recorded download run. Timestamps were replaced by 0..167 indices. Reconstruction is not disease supervision. No matching current artifacts found.
