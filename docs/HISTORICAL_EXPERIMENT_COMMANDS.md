# Historical CLoX commands recovered from Sol (21 Nov 2026)

These are **observed configurations** in the user's uploaded `experiment_commands.txt`, not newly executed or validated commands. The historical upstream scripts and collaborator paths are not portable; do not execute them unchanged.

## Standalone classification: source of the historical template

`Foundation_X/scripts/run_IntegratedModel_FineTune_Classification_CandidPTX_v1.sh` was found on Sol, **outside the transferred Foundation_X+ archive**. In the displayed first 160 lines: `cyclictask=clsFT_TESTcls_candidptxCLS`, `FXMODEL=teacher_model`, `BACKBONEMODEL=Swin-B`, `IMGSIZE=224`, `DATASETFILE=foundation6Ark6_datasets`, `BATCHSIZE=24`, `num_workers=6`, `INIT=ark`, `total_epochs=25`, `opt=sgd`, with four learning rates at `1e-5`. This is an upstream historical fine-tuning template associated with another researcher's checkpoints, **not proof it trained CLoX's reported E13 model**. The training invocation is below line 160, outside the captured excerpt; exact standalone CLoX command remains unverified.

## Standalone localization: evaluation, not training

`CANDIDPTX_BBox_Comparison/run_evaluation.sbatch` used:

- `main_Consolidated.py --taskcomponent foundation_x5_pretraining --eval --cyclictask candidptxLOC`
- `--foundationX "$P/FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth"`
- `--modelEMA True_Epoch`, Swin-B, image size 224, batch 24, `--numClasses 1`, Ark backbone, the DINO four-scale SwinBASE config, `--opt adamw`, backbone LR `1e-5`, loc encoder/decoder and segmentor LR `1e-4`.

The full evaluation script lives on Sol outside the transferred codebase. This identifies the **historical E10 localization evaluation checkpoint path**, not the original training command. `FX_CANDIDPTX_LOC_Test_E10/` is a different directory and searching it did not locate this checkpoint.

## Joint training

Use the captured CLoX-specific Slurm scripts at repository root, especially `run_CANDIDPTX_JOINT_resume_E22.sbatch`, and the dry-run-first `scripts/joint_train_portable.sh`. The E22 continuation used `main_CANDIDPTX_JOINT.py --train --cyclictask candidptxCLS_candidptxLOC`, epoch-21 resume, `--total_epochs 31`, Swin-B 224px, batch 24, AdamW, and `--modelEMA True_Epoch`.

An upstream integrated `Foundation_X/scripts/run_IntegratedModel_Foundation6_ClsLocSeg_v102.sh` uses **different** task configuration (`cls_loc_seg` across several datasets), `main.py`, and 3,000 epochs. It must **not** be misrepresented as CLoX joint training.

## Localization prediction export: critical checkpoint/head distinction

The two historical localization jobs are **not identical**:

- `CANDIDPTX_BBox_Comparison/run_evaluation.sbatch`: `FX_EXPORT_LIMIT=500`, `--eval --cyclictask candidptxLOC`, original E10 and E30 checkpoints, does **not** specify `--foundationXMODEL`.
- `CANDIDPTX_BBox_Comparison/run_full_export.sbatch`: `FX_EXPORT_LIMIT=3910`, same tasks and checkpoint paths, **adds `--foundationXMODEL model`**. The output directory is `CANDIDPTX_Full_Export/{standalone,joint}` and the export filename is `teacher.jsonl`.

Do **not** equate the output name `teacher.jsonl` with confirmed teacher checkpoint selection. Inspect effective `foundationXMODEL` defaults and the exporting `main_*.py` source before claiming teacher results. The original jobs also **delete existing `teacher.jsonl` before re-exporting**; do not execute them on important results without backup and permission.

## Joint classification evaluation

`CANDIDPTX_E30_Independent_Test/run_E30_classification.sbatch` uses `main_CANDIDPTX_JOINT.py --eval --cyclictask candidptxCLS --foundationX` pointing to joint E30 (`ckpt_E30_TH10.pth`) and explicitly `--foundationXMODEL model`. This is a model-head selection requiring verification against reported **teacher** classification AUC.

## Predictions and splits confirmed on Sol

- Train: 13,389 rows; validation: 1,938; original test: 3,910. Row counts are not unique-image counts or proof of patient-level separation.
- `CANDIDPTX_Full_Export/standalone/teacher.jsonl`: 121,553,329 bytes.
- `CANDIDPTX_Full_Export/standalone/teacher_fixed.jsonl`: 121,549,419 bytes.
- `CANDIDPTX_Full_Export/joint/teacher.jsonl`: 121,459,446 bytes.
- `CANDIDPTX_Full_Export/joint/teacher_fixed.jsonl`: 121,455,536 bytes.
- The split/filter JSON files exist. The exports were not opened; their labels and correctness remain unverified.

## Outstanding proof required

1. E10 checkpoint was found at `FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth`; checkpoint metadata and export identity remain unverified.
2. Retrieve the actual CLoX classification E13 training command, not the unrelated upstream template.
3. Retrieve the E10 standalone localization **training** command, not just its evaluation invocation.
4. Confirm whether `--foundationXMODEL model` means student rather than teacher in the custom exporter, and confirm which mode produced the paper's reported metrics.
5. Re-run downstream metrics using frozen, backed-up exports and verify the image/study matching.

## Postscript: confirmed Sol reproduction

The 3,606-image strict localization mAP evaluation and 1,000-iteration bootstrap successfully reproduced saved metrics from the prior `teacher_fixed.jsonl` exports; see `VERIFIED_REPRODUCTION.md`. This still does not validate which checkpoint component originally generated those exports.
