#!/bin/bash

#SBATCH --job-name=pi05-libero-test
#SBATCH --partition=public
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/projects/arun_balajee/soundmanip/data/eval_logs/%x-%j.out
#SBATCH --error=/storage/projects/arun_balajee/soundmanip/data/eval_logs/%x-%j.err

set -euo pipefail

echo "Job $SLURM_JOB_ID on $(hostname)  |  GPUs: ${CUDA_VISIBLE_DEVICES:-none}"

source /etc/profile.d/lmod.sh
module load conda/base
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /storage/projects/arun_balajee/soundmanip/envs/lr_env

export MUJOCO_GL=egl
export HF_HUB_CACHE=/storage/projects/arun_balajee/soundmanip/data/hf_home/hub
export HF_LEROBOT_HOME=/storage/projects/arun_balajee/soundmanip/data/lerobot
export LIBERO_CONFIG_PATH=/storage/projects/arun_balajee/soundmanip/data/libero_config
mkdir -p "$HF_HUB_CACHE" "$HF_LEROBOT_HOME" "$LIBERO_CONFIG_PATH"

REPO_ROOT=/storage/projects/arun_balajee/soundmanip/code/soundmanip
OUT_DIR=/storage/projects/arun_balajee/soundmanip/data/eval_logs/pi05_libero_spatial_task0_${SLURM_JOB_ID}

lerobot-eval \
  --config_path="$REPO_ROOT/configs/eval_pi05_libero_spatial.yaml" \
  --output_dir="$OUT_DIR"

echo "Eval log:  $OUT_DIR/eval_info.json"
echo "Video:     $OUT_DIR/videos/libero_spatial_0/eval_episode_0.mp4"