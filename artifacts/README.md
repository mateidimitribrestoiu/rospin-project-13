# External artifacts

Raw BreizhCrops/DACIA5 imagery, Sentinel-1 arrays, probability dumps and PyTorch checkpoints are excluded from Git because of size and licensing/distribution constraints. `checkpoint_manifest.json` records the exact filenames, roles, sizes and SHA-256 hashes used for the verified outputs. Obtain shared files from the project team and verify them with `Get-FileHash <file> -Algorithm SHA256` (PowerShell) or `sha256sum <file>` before running the notebooks.

Committed result JSON/CSV/PNG files are sufficient to audit all numbers used in the report and presentation without downloading the model binaries.
