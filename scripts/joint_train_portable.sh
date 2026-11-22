#!/usr/bin/env bash
# Non-destructive by default; RUN=1 starts training ON AN ALLOCATED GPU NODE ONLY.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CLOX_BASE:=$DIR}"
export CLOX_BASE
source "$DIR/scripts/clox_env.sh"
: "${CLOX_COCO_PATH:?Set CLOX_COCO_PATH to authorized VinDr-CXR data path}"
: "${CLOX_BACKBONE:?Set CLOX_BACKBONE to Ark checkpoint path}"
: "${CLOX_OUTPUT:=$CLOX_BASE/outputs/joint}"
: "${CLOX_TOTAL_EPOCHS:=30}"
: "${CLOX_RESUME:=}"
REPO="$CLOX_BASE/Foundation_X/Foundation_X+"
[[ -f "$REPO/main_CANDIDPTX_JOINT.py" ]] || { echo 'Missing joint entry point' >&2; exit 2; }
cmd=("$CLOX_PYTHON" -u main_CANDIDPTX_JOINT.py
 --taskcomponent foundation_x5_pretraining --train --numClasses 1
 --dataset_file foundation6Ark6_datasets --classification_dataset foundation6Ark6_datasets
 --num_workers 4 --coco_path "$CLOX_COCO_PATH" --weight-decay 0.0001
 --output_dir "$CLOX_OUTPUT" --config_file config/DINO/DINO_4scale_swinBASE.py
 --imgsize 224 --backbonemodel Swin-B --init ark --total_epochs "$CLOX_TOTAL_EPOCHS"
 --batch_size 24 --opt adamw --backbone_dir "$CLOX_BACKBONE"
 --lr_backbone 1e-5 --lr_locEnc 1e-4 --lr_locDec 1e-4 --lr_segmentor 1e-4
 --cyclictask candidptxCLS_candidptxLOC --serverC SOL --modelEMA True_Epoch
 --lockrelease --saveAllModel --options
 dn_scalar=100 embed_init_tgt=TRUE dn_label_coef=1.0 dn_bbox_coef=1.0
 use_ema=False dn_box_noise_scale=1.0)
if [[ -n "$CLOX_RESUME" ]]; then cmd+=(--resume "$CLOX_RESUME"); fi
printf 'Workdir: %s\nCommand:\n' "$REPO"
printf '%q ' "${cmd[@]}"; printf '\n'
if [[ "${RUN:-0}" != 1 ]]; then echo 'DRY RUN only; set RUN=1 within a GPU allocation to execute.'; exit 0; fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Refusing to train without SLURM_JOB_ID' >&2; exit 3; }
[[ -f "$CLOX_BACKBONE" ]] || { echo 'Backbone checkpoint missing' >&2; exit 4; }
[[ -d "$CLOX_COCO_PATH" ]] || { echo 'COCO path missing' >&2; exit 4; }
if [[ -n "$CLOX_RESUME" && ! -f "$CLOX_RESUME" ]]; then echo 'Resume checkpoint missing' >&2; exit 4; fi
mkdir -p "$CLOX_OUTPUT"
cd "$REPO"
exec "${cmd[@]}"
