#!/usr/bin/env bash
# Run only on a compute node with a valid allocation; evaluates existing exports.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${CLOX_BASE:?Set CLOX_BASE to Sol practice2 or another complete evaluation-data root}"
: "${CLOX_PYTHON:=$CLOX_BASE/foundationx_env/bin/python}"
: "${CLOX_LOG_DIR:=$HOME/CLoX_Code_Audit}"
[[ -n "${SLURM_JOB_ID:-}" || "${CLOX_ALLOW_NON_SLURM:-0}" == 1 ]] || { echo 'Requires allocated Slurm compute node (or explicit CLOX_ALLOW_NON_SLURM=1).' >&2; exit 2; }
[[ -x "$CLOX_PYTHON" ]] || { echo "Missing Python: $CLOX_PYTHON" >&2; exit 2; }
for f in "$CLOX_BASE/CANDIDPTX_Study_Disjoint/evaluate_train_val_disjoint.py" \
 "$CLOX_BASE/CANDIDPTX_Study_Disjoint/CANDID_PTX_test_train_val_disjoint.json" \
 "$CLOX_BASE/CANDIDPTX_Full_Export/standalone/teacher_fixed.jsonl" \
 "$CLOX_BASE/CANDIDPTX_Full_Export/joint/teacher_fixed.jsonl"; do
 [[ -s "$f" ]] || { echo "Missing or empty required input: $f" >&2; exit 3; }
done
mkdir -p "$CLOX_LOG_DIR"
export CLOX_BASE
export PYTHONPATH="$CLOX_BASE/Foundation_X/Foundation_X+:$CLOX_BASE/foundationx_timm:$CLOX_BASE/msda_py37_build:/etc/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
"$CLOX_PYTHON" -u "$CLOX_BASE/CANDIDPTX_Study_Disjoint/evaluate_train_val_disjoint.py" | tee "$CLOX_LOG_DIR/strict_map_latest.log"
if [[ "${CLOX_RUN_BOOTSTRAP:-0}" == 1 ]]; then
 bootstrap="$CLOX_BASE/CANDIDPTX_Study_Disjoint/bootstrap_train_val_disjoint.py"
 result="$CLOX_BASE/CANDIDPTX_Study_Disjoint/localization_train_val_disjoint_bootstrap_results.json"
 [[ -s "$bootstrap" ]] || { echo 'Missing bootstrap script' >&2; exit 3; }
 [[ -n "${CLOX_REPORTS_CSV:-}" && -s "${CLOX_REPORTS_CSV:-}" ]] || { echo 'Set CLOX_REPORTS_CSV to authorized study mapping CSV' >&2; exit 3; }
 if [[ -e "$result" ]]; then cp -p -- "$result" "$CLOX_LOG_DIR/strict_bootstrap_before_$(date +%Y%m%d_%H%M%S).json"; fi
 "$CLOX_PYTHON" -u "$bootstrap" | tee "$CLOX_LOG_DIR/strict_bootstrap_latest.log"
fi
