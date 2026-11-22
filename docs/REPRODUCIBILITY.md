# Reproducibility and known limitations

## Study design

CANDID-PTX classification versus bounding-box localization on the original test split of 3,910 images; filtered test of 3,606 images from 3,576 studies. Original test had 696 boxes; filtered strict subset 564 boxes (per manuscript).

## Checkpoints and metric settings

- Standalone-C teacher: epoch 13 (ROC AUC).
- Standalone-L teacher: epoch 10 (COCO AP@IoU=0.50).
- Joint-CL teacher: epoch 24 and epoch 30; main comparison epoch 30.
- Bootstrap strict subset: paired study-clustered, 1,000 replicates; manuscript reports 95% CI [1.11, 7.97] pp.

## Important blockers

- No `.pth` checkpoint files or saved prediction JSONL files were transferred.
- Dataset/annotation JSON and private image data not transferred.
- Code uses hardcoded Sol paths including private upstream data directories. Update these before running elsewhere.
- The original study splits have study overlap, even without duplicate image filenames. Patient-level disjointness was not established.
- Models were compared at different epochs, and multiple-seed variation was not evaluated.
- Strict study-disjoint AP and bootstrap reproduction **was performed on Sol** from saved prediction exports; see `VERIFIED_REPRODUCTION.md`. Fresh model checkpoint inference and classification AUC have not been rerun.
- Original Foundation X+ license imposes its own terms; review before making the repo public.

## Publishing checklist

- [ ] Review third-party license and redistribution permission.
- [ ] Replace local account/absolute paths with configuration or environment variables.
- [ ] Inspect scripts and history for secrets and identifiable medical data.
- [ ] Provide a documented secure access route for approved dataset and weights.
- [ ] Supply exact Python/CUDA/PyTorch package versions.
- [ ] Re-run the full evaluation with original checkpoints and verify numbers.
- [ ] Add automated integration tests against nonclinical synthetic data.
