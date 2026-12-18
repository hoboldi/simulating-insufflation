#!/bin/bash
#SBATCH --job-name=reconstruct-case-da3
#SBATCH --output=logs/%x-%A_%a.out  # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --array=0-7
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:RTX3090:1
# A whole case with depth from DA3, scaled by the tracked camera motion per chunk
# (scripts/vision/reconstruct_case.py --source da3). Each array task takes 1/N of the frames; afterwards
# merge them (small CPU job):
#   CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/reconstruct_case_da3.sbatch [--clips 3]
#   CASE_DIR=... sbatch --dependency=afterok:<job id> cluster/slurm/reconstruct_case_merge.sbatch --source da3
# The weights must be in the Hugging Face cache first (login node, once):
#   uv run --no-sync hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"
[[ -f third_party/depth-anything-3/pyproject.toml ]] \
  || { echo "DA3 clone missing: set it up as in third_party/README.md" >&2; exit 1; }

export HF_HUB_OFFLINE=1   # use the cached weights; compute nodes need no internet
# Slurm numbers the GPUs in PCI bus order, CUDA by default fastest first: on a node with a TITAN X and
# an RTX 3090, CUDA_VISIBLE_DEVICES would otherwise point torch at the wrong card.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi -L
# Stop here if torch can't use the GPU (DA3 would run on the CPU, about 500x slower) or got a small one.
uv run --group vision python -c "
import torch
assert torch.cuda.is_available(), 'torch cannot use the GPU'
gb = torch.cuda.get_device_properties(0).total_memory / 2**30
print('torch', torch.__version__, 'on', torch.cuda.get_device_name(), f'{gb:.0f} GB')
assert gb > 20, 'DA3 needs the 24 GB RTX 3090: torch got a smaller GPU'"
uv run --group vision python scripts/vision/reconstruct_case.py --case "$CASE_DIR" --source da3 \
  --part "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" "$@"
