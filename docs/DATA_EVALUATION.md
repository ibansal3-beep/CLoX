# CANDID-PTX dataset, splits, checkpoints and evaluation

## Data inventory on Sol, confirmed 2026-11-21

- `candidptx_splits/CANDIDPTX_cls_{train,val,test}.txt`
- `CANDIDPTX_Study_Disjoint/CANDID_PTX_test_study_disjoint.json`
- `CANDIDPTX_Study_Disjoint/CANDID_PTX_test_train_val_disjoint.json`
- `CANDIDPTX_Study_Disjoint/{evaluate_filtered,evaluate_train_val_disjoint,bootstrap_study,bootstrap_train_val_disjoint}.py`
- `CANDIDPTX_Full_Export/{bootstrap_map,verify_map}.py`
- `FX_CANDIDPTX_Training/` (29 checkpoint files counted), `FX_CANDIDPTX_JOINT_30Epochs/` (30 checkpoint files counted)

**Important:** input presence and row counts were checked on Sol; the strict localization AP and bootstrap were subsequently reproduced from saved predictions. Dataset extraction and preparation steps, patient-level disjointness, and raw checkpoint inference remain unverified. The strict study-disjoint test is reported as 3,606 images / 3,576 studies; original 3,910 images. Patient-disjoint status was not demonstrated.

## Required prediction inputs for study-disjoint evaluation

The original analysis expects BOTH:

```
$CLOX_BASE/CANDIDPTX_Full_Export/standalone/teacher_fixed.jsonl
$CLOX_BASE/CANDIDPTX_Full_Export/joint/teacher_fixed.jsonl
```

Each record is expected to contain `image_id`, `width`, `height`, `ground_truth`, `boxes`, `scores`, and `labels`. Do **not** derive these by renaming checkpoint files; they require actual inference. These JSONL files are intentionally excluded from the repository.

Portable versions of the two full-export analysis scripts and four study-disjoint analysis scripts now read the root from `CLOX_BASE` (fallback: repository parent) instead of an individual's `/scratch` path. The bootstrap scripts also require `CLOX_REPORTS_CSV` for a legally accessible `Pneumothorax_reports.csv` mapping `SOPInstanceUID` to `StudyInstanceUID`.

```bash
export CLOX_BASE=/path/to/CLoX-parent
export CLOX_REPORTS_CSV=/authorized/path/to/Pneumothorax_reports.csv
# Preflight inventory without reading private image contents:
python scripts/audit_inputs.py --base "$CLOX_BASE"
# Only after confirming BOTH JSONL prediction exports and image IDs:
cd "$CLOX_BASE"
python CANDIDPTX_Study_Disjoint/evaluate_filtered.py
python CANDIDPTX_Study_Disjoint/evaluate_train_val_disjoint.py
python CANDIDPTX_Study_Disjoint/bootstrap_study.py
python CANDIDPTX_Study_Disjoint/bootstrap_train_val_disjoint.py
```

Use the Foundation X+ Python interpreter and `source scripts/clox_env.sh` on Sol. Scripts may overwrite bootstrap result JSON files, so make copies of any prior results before executing; do not run them merely to test presence. These four evaluation commands are **documented from their source**, but **were run on the original Sol working tree on 21 Nov 2026 for the strict 3,606-image test; the packaged copy has not yet been run on Sol**.

Reported primary teacher checkpoints: classification E13, localization E10, joint E30; file naming and selected teacher head must be verified before publication. No model checkpoints or clinical images are bundled. Avoid putting source DICOM, patient metadata, and checkpoint binaries in public GitHub releases absent explicit permission.

## Updated localization export provenance

The source used for full exports is `CANDIDPTX_BBox_Comparison/run_full_export.sbatch`, with `FX_EXPORT_LIMIT=3910` and checkpoint files `FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth` and `FX_CANDIDPTX_JOINT_30Epochs/ckpt_E30_TH10.pth`. It explicitly sets `--foundationXMODEL model` despite producing a file called `teacher.jsonl`; review the weight-loading code to verify teacher vs student identity. The original script deletes prior `teacher.jsonl`, so use backups and avoid running it just to verify presence.

## Confirmed results

The original strict analysis and the 1,000-iteration study bootstrap were rerun successfully from saved prediction exports on Sol and matched the archived results; see [VERIFIED_REPRODUCTION.md](VERIFIED_REPRODUCTION.md). The original E13/E10/E30 checkpoint files were also found; see [CHECKPOINT_MANIFEST.md](CHECKPOINT_MANIFEST.md).

See [`CANDID_PTX_PREPARATION.md`](CANDID_PTX_PREPARATION.md) for exact CANDID-PTX config keys, environment overrides, expected filenames, split checks and study-disjoint limitations.
