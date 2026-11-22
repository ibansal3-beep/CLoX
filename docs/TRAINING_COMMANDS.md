# Recorded and reproducible commands

## Joint classification/localization: recorded original command

Source: `run_CANDIDPTX_JOINT_30epochs.sbatch` and `run_CANDIDPTX_JOINT_resume_E22.sbatch`. The original 30-epoch command uses Swin-B/Ark, 224px, batch 24, `candidptxCLS_candidptxLOC`, AdamW, the four distinct learning rates, and DINO 4-scale configuration. It depends on the **VinDr-CXR COCO path**, the **Ark backbone checkpoint**, and access-controlled data. See originals for complete flags.

Use the configuration-driven wrapper from a checkout in the same directory shape as the Sol working tree:

```bash
export CLOX_BASE=/scratch/ibansal3/CSE494/practice2
export CLOX_COCO_PATH=/authorized/path/to/vindr-cxr
export CLOX_BACKBONE=/authorized/path/to/ark_backbone.pth.tar
export CLOX_OUTPUT="$CLOX_BASE/outputs/joint"
# DRY-RUN: prints exact command, does not launch training
bash scripts/joint_train_portable.sh
# Only on an allocated GPU job, after validating all paths:
# RUN=1 bash scripts/joint_train_portable.sh
```

Resume example (verify checkpoint belongs to matching run):

```bash
export CLOX_RESUME="$CLOX_BASE/FX_CANDIDPTX_JOINT_30Epochs/ckpt_E21_TH9.pth"
export CLOX_TOTAL_EPOCHS=31
bash scripts/joint_train_portable.sh # preview only
```

The E22 resume used `total_epochs=31`, so do not silently change it to 30. The original sbatch has class-specific account, fixed log directories, and environment assumptions: do not submit unchanged.

## Standalone classification and localization

Model entry point `main_Consolidated.py` and related scripts exist, but the exact historical CANDID-PTX classification and localization command lines **are not established by the transferred artifacts**. Do not substitute a joint-training command or claim training parity. Recover historical `.sbatch` scripts or Slurm logs/configs and preserve exact checkpoint selection (reported standalone classification teacher E13; localization teacher E10).

No model checkpoint inference or dataset loading has been verified during this packaging step.

## Newly recovered historical commands

See [HISTORICAL_EXPERIMENT_COMMANDS.md](HISTORICAL_EXPERIMENT_COMMANDS.md). The E10 localization evaluation checkpoint is `FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth`; the historical full-export script selects `--foundationXMODEL model`, so teacher vs student selection requires inspection. Standalone CLoX training commands remain unverified.
