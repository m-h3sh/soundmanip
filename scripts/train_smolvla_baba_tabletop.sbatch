#!/bin/bash

#SBATCH --job-name=smolvla-baba-ft
#SBATCH --partition=public
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/storage/projects/arun_balajee/soundmanip/data/train_logs/%x-%j.out
#SBATCH --error=/storage/projects/arun_balajee/soundmanip/data/train_logs/%x-%j.err

set -euo pipefail

echo "Job $SLURM_JOB_ID on $(hostname)  |  GPUs: ${CUDA_VISIBLE_DEVICES:-none}"

source /etc/profile.d/lmod.sh
module load conda/base
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /storage/projects/arun_balajee/soundmanip/envs/lr_env

export MUJOCO_GL=egl
export HF_HUB_CACHE=/storage/projects/arun_balajee/soundmanip/data/hf_home/hub
export HF_LEROBOT_HOME=/storage/projects/arun_balajee/soundmanip/data/lerobot
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$HF_HUB_CACHE" "$HF_LEROBOT_HOME" \
  /storage/projects/arun_balajee/soundmanip/data/train_logs

REPO_ROOT=/storage/projects/arun_balajee/soundmanip/code/soundmanip
OUT_DIR=/storage/projects/arun_balajee/soundmanip/data/train/smolvla_baba_tabletop_${SLURM_JOB_ID}

lerobot-train \
  --config_path="$REPO_ROOT/configs/train_smolvla_baba_tabletop.yaml" \
  --output_dir="$OUT_DIR"

echo "Checkpoints: $OUT_DIR/checkpoints/"
echo "Last policy: $OUT_DIR/checkpoints/last/pretrained_model/"
