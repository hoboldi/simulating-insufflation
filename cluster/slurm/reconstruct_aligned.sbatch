#!/bin/bash
#SBATCH --job-name=reconstruct-aligned
#SBATCH --output=logs/%x-%A.out     # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A.err
#SBATCH --time=0-02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:RTX3090:1
# One wall from many DA3 chunks (scripts/vision/reconstruct_aligned.py): first the depth maps, then align + fuse:
#   CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/reconstruct_aligned.sbatch depth --clips 0-12
#   CASE_DIR=... sbatch --dependency=afterok:<job id> cluster/slurm/reconstruct_aligned.sbatch fuse --clips 0-12 --name aligned

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"
stage="${1:?first argument: depth or fuse}"; shift

export HF_HUB_OFFLINE=1               # cached weights; compute nodes need no internet
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # see reconstruct_case_da3.sbatch
uv run --group vision python -c "import torch; assert torch.cuda.is_available(), 'torch cannot use the GPU'"
uv run --group vision python scripts/vision/reconstruct_aligned.py "$stage" --case "$CASE_DIR" "$@"
