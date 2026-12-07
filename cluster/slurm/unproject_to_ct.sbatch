#!/bin/bash
#SBATCH --job-name=unproject-to-ct
#SBATCH --output=logs/%x-%A.out     # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# CPU only: ray casting through the CT needs no GPU.
# Submit from the repo root:
#   CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/unproject_to_ct.sbatch [--frame clip:frame ...]

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"

uv run --no-sync python scripts/vision/unproject_to_ct.py --case "$CASE_DIR" "$@"
