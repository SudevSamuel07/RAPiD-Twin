# Reproducibility and Notebook Inventory

The read-only audit found 37 notebook paths: 36 valid JSON notebooks and one malformed root-level `DT.ipynb` fragment. Parsed notebooks contained 557 code cells (366 marked executed, 191 unexecuted), 8 saved error outputs, and 2 exact duplicate groups.

Execution counts and saved outputs are historical metadata; they do not prove that the current source runs in a clean environment.

## Notebook selection guidance
- `datasets/extracted/DT_V2.ipynb`: strongest integrated Phase 1 to 2 notebook; 64/64 code cells marked executed and no saved errors.
- Main Phase 3 retinal encoder notebook: preferred source; checkpoint copy is a historical snapshot.
- Main Phase 7 disease-head notebook: preferred source; checkpoint copy has more saved execution outputs but identical code cells.
- Older standalone Phase 2 notebook: legacy/experimental due to non-contiguous graph IDs.
- Preserve `.ipynb_checkpoints` as historical evidence; do not delete automatically.
- Root `DT.ipynb` was recoverable in memory by restoring a missing JSON prefix; original file was not rewritten.

## Saved errors included
`BATCH_SIZE` undefined; missing Phase 1 checkpoint; Phase 3 syntax and dict-shape errors; Phase 4 syntax error; Phase 7 `CORNOrdinalLoss` undefined; and a downloader `KeyboardInterrupt`.

## Needed for reproducibility
Create a dependency manifest from actual imports, record Python/CUDA/PyTorch versions, pin tested packages, document authorised dataset acquisition, retain sample IDs and split manifests, map checkpoints to source/config versions, and add clean-kernel smoke tests. Do not run full training notebooks merely to prepare documentation.
