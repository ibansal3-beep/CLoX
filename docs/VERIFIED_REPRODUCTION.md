# CLoX: externally executed reproduction evidence, 21 November 2026

## Strict study-disjoint localization (reproduced)

Executed by the researcher on ASU Sol CPU compute node `sg002` using
`CANDIDPTX_Study_Disjoint/evaluate_train_val_disjoint.py` from the working tree.
Both prediction exports contained 3,910 original records, of which **3,606**
matched the strict test image IDs. The script completed with **exit code 0**.

| Metric | Standalone E10 | Joint E30 |
|---|---:|---:|
| COCO AP at IoU=0.50 | 0.32943127053191545 | 0.3726417069142984 |
| COCO AP at IoU=0.40 | 0.37515521078185965 | 0.4204912656846318 |
| COCO AP at IoU=0.50:0.95 | 0.228 (3 decimals) | 0.236 (3 decimals) |
| COCO AP at IoU=0.75 | 0.207 (3 decimals) | 0.181 (3 decimals) |

## Paired bootstrap (reproduced)

Executed `CANDIDPTX_Study_Disjoint/bootstrap_train_val_disjoint.py` on Sol;
existing result JSON was backed up before rerunning. The rerun matched all ten
fields against the saved reference exactly:

- 3,606 images, 3,576 studies; 1,000 study-cluster bootstrap replicates, seed 42.
- Difference in AP@0.50: **+0.04321043638238292** (4.32 percentage points).
- 95% percentile interval: **[0.011108176604948231, 0.079695534368643]**
  (1.11 to 7.97 percentage points).
- Approximate bootstrap p-value: **0.013986013986013986**.

**Reproduction scope:** the above recomputes metrics from existing prediction
exports. It is not new checkpoint inference, independent re-training,
validation of teacher-versus-student export provenance, an external validation
cohort, or proof of patient-disjoint partitioning. The standalone and joint
checkpoints have different training durations; no causal joint-training claim.

## Ready-to-run commands

On a **compute node**, with a compatible Foundation X+ environment and legal
access to the private exported prediction JSONL and study mapping data:

```bash
export CLOX_BASE=/scratch/ibansal3/CSE494/practice2
export CLOX_REPORTS_CSV=/authorized/path/Pneumothorax_reports.csv
bash /path/to/checkout/scripts/run_strict_evaluation.sh
# Only for additional bootstrap reproduction; a backup of any previous result
# is taken before the analysis script writes its JSON.
CLOX_RUN_BOOTSTRAP=1 bash /path/to/checkout/scripts/run_strict_evaluation.sh
```

The runner does not launch training or request GPUs. It refuses to operate on a
login node by default and logs results under `CLOX_LOG_DIR` (default `$HOME/CLoX_Code_Audit`).

Original JSONL predictions, study annotations and report CSV are **not**
contained in this repository. The scripts cannot reproduce the reported
figures without those inputs.
