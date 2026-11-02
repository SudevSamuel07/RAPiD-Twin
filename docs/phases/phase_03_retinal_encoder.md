# Phase 3 : Retinal Image Encoder

Architecture: ConvNeXt-Small pretrained backbone, FPN with 256 channels per level, global context head producing a 256-D embedding; 52,251,744 parameters. Smoke test recorded `(2,256)` embeddings and four FPN maps at 128², 64², 32², and 16² for 512 input.

Historical extraction logs report 3,967 train and 3,967 validation embeddings, conflicting with SSL dataset count 2,280 and inherited loader counts. A later cell failed because embedding object was a dictionary. Latest artifact scan found visualization files but did not match expected checkpoint/embedding files. Final training completion and split integrity unresolved.
