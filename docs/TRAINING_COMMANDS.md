# CLoX training and evaluation commands

## Reproduced environment

The original experiment on ASU Sol used Python 3.7.12, PyTorch 1.11.0.post202 (CUDA 11.2), timm 0.6.13 from an additional source directory, and the separately compiled Python 3.7 DINO CUDA extension. See `INSTALL_SOL.md` for environment variables. Run GPU work only inside an allocated compute node.

## Joint training — exact recorded CLI configuration

The authoritative historical launch files are `run_CANDIDPTX_JOINT_30epochs.sbatch` and `run_CANDIDPTX_JOINT_resume_E22.sbatch`. The runnable **configuration-matching preview** is:

```bash
export CLOX_BASE=/scratch/ibansal3/CSE494/practice2
export CLOX_COCO_PATH=/authorized/VinDr-CXR/1.0.0
export CLOX_BACKBONE=/authorized/Ark_backbone.pth.tar
export CLOX_OUTPUT="$CLOX_BASE/outputs/joint_new_run"
bash scripts/joint_train_portable.sh # DRY RUN, prints full CLI
# After verifying preview + allocation + data, RUN=1 bash scripts/joint_train_portable.sh
```

Joint task: `main_CANDIDPTX_JOINT.py --taskcomponent foundation_x5_pretraining --train --cyclictask candidptxCLS_candidptxLOC --numClasses 1 --dataset_file foundation6Ark6_datasets --classification_dataset foundation6Ark6_datasets --config_file config/DINO/DINO_4scale_swinBASE.py --imgsize 224 --backbonemodel Swin-B --init ark --batch_size 24 --opt adamw --lr_backbone 1e-5 --lr_locEnc 1e-4 --lr_locDec 1e-4 --lr_segmentor 1e-4 --modelEMA True_Epoch --saveAllModel` with dataset, initialization, output, and DINO option arguments reproduced by the launcher.

The historical E22 resume uses `CLOX_RESUME=.../ckpt_E21_TH9.pth` and `CLOX_TOTAL_EPOCHS=31`. Do not claim an equal-epoch comparison to standalone models.

## Standalone classification E13 and localization E10 — training history limitations

The exact standalone CLoX training invocations are **not present in the transferred original code archive**. An upstream historical fine-tuning script `run_IntegratedModel_FineTune_Classification_CandidPTX_v1.sh` references `clsFT_TESTcls_candidptxCLS` with Swin-B, batch 24, SGD and 25 total epochs, but uses another researcher's source/model paths and is **not proof it produced E13**. Do not label it the CLoX E13 command. The E10 localization evaluation command below is verified from the original Slurm script but **does not establish its training command**.

## Evaluation from the three verified checkpoint *paths*

Checkpoint locations on Sol:

| Task | Checkpoint |
|---|---|
| Standalone classification | `$CLOX_BASE/FX_CANDIDPTX_Training/ckpt_E13_TH9.pth` |
| Standalone localization | `$CLOX_BASE/FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth` |
| Joint classification/localization | `$CLOX_BASE/FX_CANDIDPTX_JOINT_30Epochs/ckpt_E30_TH10.pth` |

```bash
export CLOX_BASE=/scratch/ibansal3/CSE494/practice2
export CLOX_COCO_PATH=/authorized/VinDr-CXR/1.0.0
export CLOX_BACKBONE=/authorized/Ark_backbone.pth.tar
for task in loc_standalone loc_joint cls_standalone cls_joint; do
  CLOX_EVAL_TASK="$task" bash scripts/evaluate_checkpoint_portable.sh
done
```

All four are **dry runs**, not completed inference. They express the recorded localization and joint-classification evaluation flags, and a **candidate** standalone-classification E13 eval invocation based on the corresponding `main_Consolidated.py` interface; standalone-classification evaluation is not historically confirmed from a Sol job file. By default `CLOX_EVAL_SELECT=model` matches the historical full-export script; this is a checkpoint-loader selector **not conclusive evidence about which prediction branch produced `teacher.jsonl`**. Set `CLOX_EVAL_SELECT=teacher_model` for a different explicit loader-selection request only after verifying model semantics. `RUN=1` requires GPU allocation, all paths, and a **new** output directory; it has not been end-to-end validated.

## Strict localization metric analysis, already rerun on the original Sol tree

Use `scripts/run_strict_evaluation.sh` on a compute node with existing `teacher_fixed.jsonl` predictions and the strict annotations. The reference reproduction is **standalone 0.32943127053191545**, **joint 0.3726417069142984**, difference **0.04321043638238292**. The 1,000-sample study bootstrap rerun matched the existing archive exactly with 95% CI **[0.011108176604948231, 0.079695534368643]**. Both reruns used prior prediction exports; fresh checkpoint-based inference and classification AUC have not been rerun.

For the historical export scripts, see `HISTORICAL_EXPERIMENT_COMMANDS.md` and `docs/DATA_EVALUATION.md`. **Do not execute the original export Slurm script unchanged:** it removes existing export files.
