# Architecture and Data Flow

The intended design has three input branches: retinal vessel structure, retinal image appearance, and physiological time series.

1. **Structure branch:** fundus image → vessel segmentation → graph extraction → edge-aware graph attention encoder → 256-D graph embedding.
2. **Appearance branch:** fundus image → ConvNeXt-Small + FPN → global context head → 256-D retinal embedding.
3. **Physiology branch:** 168 hourly steps × 8 channels → missingness/time representation → temporal convolution + Transformer → 256-D physiology embedding and reconstruction.
4. **Fusion:** Q-Former-style query bottleneck or cross-modal self-attention → 256-D fused representation.
5. **Temporal and downstream:** temporal state model → health-state vector, quantile outputs, anomaly score → experimental task heads and reliability concepts.

The architecture is a map of intended modules. It does not prove complete integration with matched real-patient records.

## Critical integration boundary

The audited fusion code aligns rows by index and tops up shorter modalities with repeated random rows. Inspected graph and embedding artifacts do not retain stable patient/source identifiers. Equal tensor shapes do not prove that modalities belong to the same patient. Patient-level multimodal correspondence is therefore not established.

## Legacy graph batching

The older standalone Phase 2 notebook uses cumulative node counts as graph IDs, creating non-contiguous IDs and oversized graph-slot outputs. The newer integrated `DT_V2.ipynb` uses contiguous IDs through `enumerate(batch)` and fixes this specific defect.
