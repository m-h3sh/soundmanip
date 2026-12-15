# soundmanip

Extending VLAs with audio context, including using audio for planning in manipulation tasks. The simulation is setup with the LeRobot library from Hugging Face, and VLAs first tested with the LIBERO framework. In extension, we add a custom lerobot policy which adds audio on a $\pi_{0.5}$ VLA, and other architectural changes.

## Repo layout

```text
configs/     -train/eval YAML files
scripts/     -bash and SLURM scripts
soundmanip/  -shared architecture / audio / planning changes
policies/
  lerobot_policy_pi05_audio/   -LeRobot custom policy plugin
```

## Setup

### 1. Conda Environment

```bash
module load conda/base
mamba env create -p <project>/envs/lr_env \
  -f <project>/envs/lr_env.yml
conda activate <project>/envs/lr_env
```

### 2. PyTorch

```bash
pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision
pip install --index-url https://download.pytorch.org/whl/cpu torchcodec
```

### 3. Install LeRobot

```bash
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install 'lerobot[training,pi,libero,evaluation]'
```

### 4. HF Hub authentication

```bash
hf auth login
```

Accept the license for `google/paligemma-3b-pt-224` on the Hub with that same account. The eval downloads its tokenizer from there.

## Eval $\pi_{0.5}$

To run a simple evaluation for the $\pi_{0.5}$ VLA, we run it on one LIBERO-Spatial task, one episode, using the published checkpoint `lerobot/pi05_libero_finetuned`. Configuration is in `configs/eval_pi05_libero_spatial.yaml`.

```bash
sbatch scripts/eval_pi05_libero_spatial.sbatch
```

The job log and the rollout video are written under `<project>/data/eval_logs/`.
