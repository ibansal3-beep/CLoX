# CLoX path portability status

## Implemented in the packaged repository

- `Foundation_X/Foundation_X+/config/config_datasets.py`: CANDID-PTX image and segmentation root via `CLOX_CANDID_ROOT`, classification splits via `CLOX_SPLITS_DIR`, localization/segmentation annotations via `CLOX_CANDID_ANNOTATIONS`, and upstream default root via `CLOX_DATASET_DIR`. Unset environment variables preserve original defaults.
- Four primary/evaluation `main_*.py` entry points now allow `CLOX_COCO_PATH` as the parser default; explicit CLI `--coco_path` still wins.
- `CANDIDPTX_Full_Export/{verify_map,bootstrap_map}.py` and the four study-disjoint scripts take root from `CLOX_BASE` (default repository parent).
- `scripts/joint_train_portable.sh`: dry-run-first, configurable Ark backbone, VinDr-CXR data, output, resume and epochs.
- `scripts/evaluate_checkpoint_portable.sh`: dry-run-first four-task evaluation command preview, explicit checkpoint and model/teacher selection, refuses existing output directories if `RUN=1`.
- `scripts/validate_candid_splits.py`: metadata-only count/duplicate/line-overlap checks.

## Still inherited and not completely portable

Other legacy Foundation X+ dataset configurations contain fixed upstream `/data` or `/scratch` locations. `datasets_medical.py` and `datasets/coco.py` contain paths for **other datasets**. Original root-level `.sbatch` scripts are preserved unchanged for experiment provenance and still contain Sol-only account, log, and checkpoint locations; never submit them unchanged on another cluster. Data may not exist outside the original authorized Sol mounts. The alternate model export entry points have not been rerun after these changes.

## Tests needed before claiming end-to-end portability

Perform dry-run checks, inspect resolved `DATASETS_CONFIG` entries in the existing Sol Python environment, run a controlled model/dataloader smoke test in an allocated compute node, and rerun strict evaluation on the **packaged copy**. A clean independent environment setup and original prediction generation have not been demonstrated.
