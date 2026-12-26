#!/bin/bash

#SBATCH --job-name=so101-collect-all
#SBATCH --partition=public
#SBATCH --gres=gpu:k80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=/storage/projects/arun_balajee/soundmanip/data/collect_logs/%x-%j.out
#SBATCH --error=/storage/projects/arun_balajee/soundmanip/data/collect_logs/%x-%j.err

#   sbatch scripts/collect_so101_tabletop_all.sbatch                               # 200 episodes
#   NUM_EPISODES=50 sbatch scripts/collect_so101_tabletop_all.sbatch --resume      # 50 more

set -euo pipefail

echo "Job $SLURM_JOB_ID on $(hostname)  |  GPUs: ${CUDA_VISIBLE_DEVICES:-none}"

source /etc/profile.d/lmod.sh
module load conda/base
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /storage/projects/arun_balajee/soundmanip/envs/lr_env

export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1

REPO_ROOT=/storage/projects/arun_balajee/soundmanip/code/soundmanip

exec python "$REPO_ROOT/soundmanip/scripted_collect_all.py" \
  --num-episodes "${NUM_EPISODES:-200}" "$@"
