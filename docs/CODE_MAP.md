# Verified source-code map

These paths were inspected in the provided November 2026 archive.

| File / directory | Role |
|---|---|
| `Foundation_X/Foundation_X+/main_CANDIDPTX_JOINT.py` | Joint task training entry point |
| `Foundation_X/Foundation_X+/main_Consolidated.py` | Foundation X+ integrated training / original main entry point |
| `Foundation_X/Foundation_X+/datasets_medical.py` | Medical imaging dataset interfaces |
| `Foundation_X/Foundation_X+/config/config_datasets.py` | Dataset paths and head mappings |
| `Foundation_X/Foundation_X+/models/dino/` | DINO localization/transformer components |
| `Foundation_X/Foundation_X+/engine.py` | Training/evaluation engine |
| `CANDIDPTX_Study_Disjoint/evaluate_filtered.py` | Study-filtered AP evaluation |
| `CANDIDPTX_Study_Disjoint/evaluate_train_val_disjoint.py` | Strict train+val study-filtered AP evaluation |
| `CANDIDPTX_Study_Disjoint/bootstrap_study.py` | Study-level uncertainty analysis |
| `CANDIDPTX_Study_Disjoint/bootstrap_train_val_disjoint.py` | Strict study-clustered uncertainty analysis |
| `CANDIDPTX_Full_Export/verify_map.py` | Exported-prediction COCO AP verification |
| `CANDIDPTX_Full_Export/bootstrap_map.py` | Paired AP bootstrap script |
| `CANDIDPTX_BBox_Comparison/render_comparison.py` | Qualitative ground truth vs model predictions |
| `run_CANDIDPTX_JOINT_30epochs.sbatch` | Historical 30-epoch Sol job |

`CANDIDPTX_BBox_Comparison/code/` contains copied training/evaluation files used for qualitative evaluation and is retained as a distinct provenance snapshot.

Not packaged: the `FX_CANDIDPTX_*` output directories, E10/E13/E30 model checkpoints, original experiment JSON configs and Slurm results, the CANDID-PTX split/annotation JSON, and the `teacher_fixed.jsonl` exports. They were **not present in the supplied source archive**, or were deliberately excluded for privacy/size.
