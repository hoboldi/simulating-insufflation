#!/bin/bash
#SBATCH --job-name=reconstruct-case-merge
#SBATCH --output=logs/%x-%A.out     # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A.err
#SBATCH --time=0-02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Merge the parts of reconstruct_case_{ct,da3}.sbatch, draw the figures, compare with the CT surface:
#   CASE_DIR=... sbatch --dependency=afterok:<job id> cluster/slurm/reconstruct_case_merge.sbatch --source ct
#   CASE_DIR=... sbatch --dependency=afterok:<job id> cluster/slurm/reconstruct_case_merge.sbatch --source da3

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"

uv run --group vision python scripts/vision/reconstruct_case.py --case "$CASE_DIR" --merge "$@"
