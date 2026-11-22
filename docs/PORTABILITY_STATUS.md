# Hardcoded paths: what has and has not been changed

- Four original `CANDIDPTX_Study_Disjoint/*.py` scripts were changed in the **packaged copy** to accept `CLOX_BASE`. Both bootstrap scripts additionally use `CLOX_REPORTS_CSV`. No original Sol source was changed by this package construction.
- A new `scripts/joint_train_portable.sh` accepts `CLOX_COCO_PATH`, `CLOX_BACKBONE`, `CLOX_OUTPUT`, `CLOX_RESUME`, `CLOX_TOTAL_EPOCHS`. Default is dry-run; `RUN=1` requires Slurm allocation and validates key files.
- Original Slurm historical files remain unchanged for provenance, including absolute paths and allocation/account lines. They are **not portable**.
- Other Foundation X+ paths (including dataset config and 7 scanned source Python files), `CANDIDPTX_Full_Export`, and `CANDIDPTX_BBox_Comparison` may still be hardcoded. No blanket replacement was attempted because path semantics differ and could alter the training dataset.
- This package is not a proof of total reproducibility or clean public redistribution. Review third-party license and sources before publishing.
