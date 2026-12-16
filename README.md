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

(replace `<project>` with the project root, e.g.
`/storage/projects/<prof>/soundmanip`)

```bash
module load conda/base
source "$(conda info --base)/etc/profile.d/conda.sh"

mamba env create -p <project>/envs/lr_env \
  -f <project>/envs/lr_env.yml
conda activate <project>/envs/lr_env
```

### 2. PyTorch

```bash
pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.10.0 torchvision==0.25.0
pip install --index-url https://download.pytorch.org/whl/cpu \
  torchcodec==0.10.0
```

### 3. Install LeRobot

```bash
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install 'lerobot[training,pi,libero,evaluation]'
```

### 4. Hugging Face
LeRobot already installs `huggingface_hub`. If `hf` is missing:

```bash
pip install -U "huggingface_hub[cli]"
```

Log in:

```bash
hf auth login
hf auth whoami
```

Accept the license for `google/paligemma-3b-pt-224` on the Hub with that same account.

### 5. Download HF assets

In case the compute nodes cannot reach the network.

```bash
export HF_HUB_CACHE=<project>/data/hf_home/hub
mkdir -p "$HF_HUB_CACHE"

# Policy, tokenizer
hf download lerobot/pi05_libero_finetuned
hf download google/paligemma-3b-pt-224

# LIBERO MuJoCo meshes/scenes
LIBERO_ASSETS=<project>/envs/lr_env/lib/python3.12/site-packages/libero/libero/assets
hf download lerobot/libero-assets --repo-type dataset --local-dir "$LIBERO_ASSETS"
test -f "$LIBERO_ASSETS/scenes/libero_tabletop_base_style.xml"
```

## Eval $\pi_{0.5}$

To run a simple evaluation for the $\pi_{0.5}$ VLA, we run it on one LIBERO-Spatial task, one episode, using the published checkpoint `lerobot/pi05_libero_finetuned`. Configuration is in `configs/eval_pi05_libero_spatial.yaml`.

```bash
sbatch scripts/eval_pi05_libero_spatial.sbatch
```

The job log and the rollout video are written under `<project>/data/eval_logs/`.
