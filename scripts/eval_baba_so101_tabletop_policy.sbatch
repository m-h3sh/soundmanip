#!/bin/bash

#SBATCH --job-name=baba-policy-eval
#SBATCH --partition=public
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$HF_HUB_CACHE" "$HF_LEROBOT_HOME" \
  /storage/projects/arun_balajee/soundmanip/data/eval_logs

REPO_ROOT=/storage/projects/arun_balajee/soundmanip/code/soundmanip
OUT_ROOT=/storage/projects/arun_balajee/soundmanip/data/eval_logs/baba_so101_tabletop_policy_${SLURM_JOB_ID}
CKPT="${CKPT:-/storage/projects/arun_balajee/soundmanip/data/hf_home/hub/models--BabaOriley--so101_tabletop_smolvla/snapshots/024498856685e78b7e13b8ed554b515b83338b91/checkpoints/018000/pretrained_model}"

echo "Policy: $CKPT"
echo "Out:    $OUT_ROOT"

# Same prompts as our finetune eval. Judge from videos/; env success is still all-four.
declare -A INSTRUCTIONS=(
  [red]="Pick up the red cube and place it in the green box."
  [green]="Pick up the green cube and place it in the green box."
  [blue]="Pick up the blue cube and place it in the green box."
  [yellow]="Pick up the yellow cube and place it in the green box."
  [red_blue]="Pick up the red cube and the blue cube and place them in the green box."
  [all]="Put all the cubes in the green box."
)

for slug in red green blue yellow red_blue all; do
  instruction="${INSTRUCTIONS[$slug]}"
  out="$OUT_ROOT/$slug"
  echo "=== $slug === $instruction"
  kwargs="$(python -c 'import json,sys; print(json.dumps({
    "episode_length": 900,
    "observation_height": 240,
    "observation_width": 240,
    "instruction": sys.argv[1],
    "cameras": {"front": "front", "wrist": "wrist_cam"},
  }))' "$instruction")"
  lerobot-eval \
    --config_path="$REPO_ROOT/configs/eval_baba_so101_tabletop_policy.yaml" \
    --policy.path="$CKPT" \
    --env.make_env_kwargs="$kwargs" \
    --output_dir="$out"
  echo "Videos: $out/videos/"
done

echo "All runs under: $OUT_ROOT"
