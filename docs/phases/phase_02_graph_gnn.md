# Phase 2 : Retinal Graph Extraction and GNN

The integrated `DT_V2.ipynb` extracts graph objects and uses a custom collate function that assigns contiguous graph IDs. Historical output: 1,599 train graph entries, 185 validation, 930,432 parameters, 80 epochs, best validation NT-Xent 0.0671, embeddings `[1599,256]` and `[185,256]`. Train entries include sampler draws and are not proven unique images.

The older standalone Phase 2 notebook assigns graph IDs using cumulative node counts, causing sparse oversized graph-slot outputs. Do not interpret its `[60303,256]` tensor as 60,303 graph embeddings for 928 graphs. Graph cache/embedding artifacts do not preserve stable patient/source IDs. NT-Xent is not disease accuracy.
