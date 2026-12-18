#!/bin/bash
#SBATCH --job-name=pi05
#SBATCH --partition=gpu-a100
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
#SBATCH --output=train_%j.out
#SBATCH --mail-type=END,FAIL

DATASET=$1
NAME=$2
STEPS=${3:-20000}

BATCH=32
LR=2.5e-5
GRAD_CKPT=true
FREEZE_VISION=false
EXPERT_ONLY=false
SAVE_FREQ=2000
NUM_WORKERS=8
SEED=1000

if [ -z "$DATASET" ] || [ -z "$NAME" ]; then
  echo "usage: sbatch train_pi05.sh DATASET NAME [STEPS] [extra lerobot-train args]"; exit 1
fi

POLICY="--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base --policy.dtype=bfloat16"
POLICY="$POLICY --policy.gradient_checkpointing=$GRAD_CKPT"
POLICY="$POLICY --policy.freeze_vision_encoder=$FREEZE_VISION"
POLICY="$POLICY --policy.train_expert_only=$EXPERT_ONLY"
POLICY="$POLICY --policy.optimizer_lr=$LR"

module load 2026 miniconda3
unset CONDA_SHLVL
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lerobot
export HF_HOME=/scratch/$USER/hf TORCH_HOME=/scratch/$USER/torch
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 XDG_CACHE_HOME=/scratch/$USER/.cache

srun lerobot-train $POLICY \
  --policy.push_to_hub=false \
  --dataset.repo_id=wolfL/$DATASET \
  --dataset.root=/scratch/$USER/datasets/$DATASET \
  --dataset.video_backend=pyav \
  --output_dir=/scratch/$USER/outputs/$NAME \
  --batch_size=$BATCH \
  --num_workers=$NUM_WORKERS \
  --save_freq=$SAVE_FREQ \
  --seed=$SEED \
  --steps=$STEPS \
  "${@:4}"
