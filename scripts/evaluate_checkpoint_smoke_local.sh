#!/usr/bin/env bash
# Preview existing CLoX evaluation invocations; explicitly run only on allocated GPU node.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CLOX_BASE:?Set CLOX_BASE to complete Sol data root}"
source "$DIR/scripts/clox_env.sh"
: "${CLOX_COCO_PATH:?Set CLOX_COCO_PATH to authorized VinDr-CXR data directory}"
: "${CLOX_BACKBONE:?Set CLOX_BACKBONE to Ark checkpoint}"
: "${CLOX_EVAL_TASK:=loc_standalone}"
: "${CLOX_OUTPUT:=$CLOX_BASE/outputs/eval_${CLOX_EVAL_TASK}}"
: "${CLOX_EXPORT_LIMIT:=3910}"
: "${CLOX_EVAL_SELECT:=model}"
case "$CLOX_EVAL_TASK" in
 loc_standalone)
  script=main_Consolidated.py; cycle=candidptxLOC; checkpoint="${CLOX_CHECKPOINT:-$CLOX_BASE/FX_CANDIDPTX_LOC_SmokeTest/ckpt_E10_TH10.pth}";;
 loc_joint)
  script=main_CANDIDPTX_JOINT.py; cycle=candidptxLOC; checkpoint="${CLOX_CHECKPOINT:-$CLOX_BASE/FX_CANDIDPTX_JOINT_30Epochs/ckpt_E30_TH10.pth}";;
 cls_joint)
  script=main_CANDIDPTX_JOINT.py; cycle=candidptxCLS; checkpoint="${CLOX_CHECKPOINT:-$CLOX_BASE/FX_CANDIDPTX_JOINT_30Epochs/ckpt_E30_TH10.pth}";;
 cls_standalone)
  script=main_Consolidated.py; cycle=candidptxCLS; checkpoint="${CLOX_CHECKPOINT:-$CLOX_BASE/FX_CANDIDPTX_Training/ckpt_E13_TH9.pth}";;
 *) echo 'CLOX_EVAL_TASK must be loc_standalone, loc_joint, cls_standalone or cls_joint' >&2; exit 2;;
esac
[[ "$CLOX_EVAL_SELECT" == model || "$CLOX_EVAL_SELECT" == teacher_model ]] || { echo 'CLOX_EVAL_SELECT must be model or teacher_model' >&2; exit 2; }
repo="$CLOX_BASE/Foundation_X/Foundation_X+"
work="$CLOX_BASE/CANDIDPTX_BBox_Comparison/code"
if [[ -f "$work/$script" ]]; then entry="$work/$script"; else entry="$repo/$script"; fi
cmd=("$CLOX_PYTHON" -u "$entry" --taskcomponent foundation_x5_pretraining --eval --numClasses 1
 --dataset_file foundation6Ark6_datasets --classification_dataset foundation6Ark6_datasets
 --num_workers 4 --coco_path "$CLOX_COCO_PATH" --weight-decay 0.0001
 --output_dir "$CLOX_OUTPUT" --config_file config/DINO/DINO_4scale_swinBASE.py
 --imgsize 224 --backbonemodel Swin-B --init ark --batch_size 24 --opt adamw
 --backbone_dir "$CLOX_BACKBONE" --lr_backbone 1e-5 --lr_locEnc 1e-4
 --lr_locDec 1e-4 --lr_segmentor 1e-4 --cyclictask "$cycle"
 --serverC SOL --modelEMA True_Epoch --foundationX "$checkpoint"
 --foundationXMODEL "$CLOX_EVAL_SELECT" --debug --lockrelease --options
 dn_scalar=100 embed_init_tgt=TRUE dn_label_coef=1.0 dn_bbox_coef=1.0
 use_ema=False dn_box_noise_scale=1.0)
printf 'Task=%s checkpoint=%s selection=%s\n' "$CLOX_EVAL_TASK" "$checkpoint" "$CLOX_EVAL_SELECT"
printf 'Working directory: %s\nCommand:\n' "$repo"
printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "${RUN:-0}" != 1 ]]; then echo 'DRY RUN ONLY; no inference performed.'; exit 0; fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Requires Slurm GPU allocation' >&2; exit 3; }
[[ -f "$checkpoint" && -f "$CLOX_BACKBONE" && -d "$CLOX_COCO_PATH" ]] || { echo 'Missing checkpoint, backbone, or COCO directory' >&2; exit 3; }
[[ -f "$entry" ]] || { echo 'Missing entry point' >&2; exit 3; }
[[ ! -e "$CLOX_OUTPUT" ]] || { echo 'Refusing to use existing output directory; select a new CLOX_OUTPUT' >&2; exit 3; }
mkdir -p "$CLOX_OUTPUT"
export FX_EXPORT_DIR="$CLOX_OUTPUT" FX_EXPORT_LIMIT="$CLOX_EXPORT_LIMIT"
export PYTHONPATH="$work:$repo:${PYTHONPATH:-}"
cd "$repo"
exec "${cmd[@]}"
