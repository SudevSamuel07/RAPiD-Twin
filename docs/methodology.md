# Methodology

This project is organized as sequential experimental modules. The methodology below distinguishes design intent from execution evidence.

- **Segmentation:** train a convolutional model to estimate retinal vessel masks. Validation threshold selection and multi-scale TTA are recorded; threshold tuning used the validation set.
- **Graph learning:** transform vessel structures into graph objects and learn representations using a contrastive objective plus reconstruction. NT-Xent is a representation-learning loss, not disease accuracy.
- **Retinal encoding:** ConvNeXt-Small and FPN produce multi-scale image features and a 256-D representation.
- **Physiology:** process 168×8 windows with missingness indicators, time embeddings, temporal convolutions, and Transformer layers. Training objective is masked reconstruction, not disease supervision.
- **Fusion:** combine three 256-D modality embeddings. Current row-index alignment does not establish patient identity.
- **Temporal modelling:** map embedding sequences to state and quantile outputs. Recorded training is synthetic and has padding-mask issues.
- **Disease/reliability:** experimental downstream modules; disease-head saved metrics are synthetic-only, reliability notebook source is unexecuted.
