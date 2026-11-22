#!/bin/bash
#SBATCH --job-name=candid_resume_E22
#SBATCH --account=class_cse49478170fall2026
#SBATCH --partition=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ibansal3/CSE494/practice2/FX_CANDIDPTX_JOINT_30Epochs/slurm-%j.out
#SBATCH --error=/scratch/ibansal3/CSE494/practice2/FX_CANDIDPTX_JOINT_30Epochs/slurm-%j.err

set -euo pipefail

P="/scratch/ibansal3/CSE494/practice2"
REPO="$P/Foundation_X/Foundation_X+"
OUT="$P/FX_CANDIDPTX_JOINT_30Epochs"
PYTHON="$P/foundationx_env/bin/python"


export PYTHONPATH="$P/foundationx_timm:$P/msda_py37_build:/etc/python"
export CUDA_HOME="/packages/envs/alphapose-cuda-11.3"
export TORCH_CUDA_ARCH_LIST="8.0"
export LD_LIBRARY_PATH="$CUDA_HOME/lib/python3.7/site-packages/torch/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$CUDA_HOME/bin:$PATH"

cd "$REPO"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start: $(date)"
nvidia-smi

"$PYTHON" -u main_CANDIDPTX_JOINT.py \
  --taskcomponent foundation_x5_pretraining \
  --train \
  --numClasses 1 \
  --dataset_file foundation6Ark6_datasets \
  --classification_dataset foundation6Ark6_datasets \
  --num_workers 4 \
  --coco_path /scratch/jliang12/data/VinDr-CXR/physionet.org/files/vindr-cxr/1.0.0/ \
  --weight-decay 0.0001 \
  --output_dir "$OUT" \
  --config_file config/DINO/DINO_4scale_swinBASE.py \
  --imgsize 224 \
  --backbonemodel Swin-B \
  --init ark \
  --total_epochs 31 \
  --resume /scratch/ibansal3/CSE494/practice2/FX_CANDIDPTX_JOINT_30Epochs/ckpt_E21_TH9.pth \
  --batch_size 24 \
  --opt adamw \
  --backbone_dir "$P/../practice1/2026Fall-CSE507-Ark-Container/vindr_cxr_only_seed_100/models/checkpoints/cycle_0200_vindr_cxr_only_seed_100.pth.tar" \
  --lr_backbone 1e-5 \
  --lr_locEnc 1e-4 \
  --lr_locDec 1e-4 \
  --lr_segmentor 1e-4 \
  --cyclictask candidptxCLS_candidptxLOC \
  --serverC SOL \
  --modelEMA True_Epoch \
  --lockrelease \
  --saveAllModel \
  --options \
    dn_scalar=100 \
    embed_init_tgt=TRUE \
    dn_label_coef=1.0 \
    dn_bbox_coef=1.0 \
    use_ema=False \
    dn_box_noise_scale=1.0

echo "Finished: $(date)"
