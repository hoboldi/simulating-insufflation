#!/bin/bash
#SBATCH --job-name=reconstruct-case-ct
#SBATCH --output=logs/%x-%A_%a.out  # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --array=0-15
#SBATCH --time=0-06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# A whole case with depth from the CT (scripts/vision/reconstruct_case.py --source ct), CPU only.
# Each array task takes 1/N of the frames; afterwards merge them (small CPU job):
#   CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/reconstruct_case_ct.sbatch [--clips 3]
#   CASE_DIR=... sbatch --dependency=afterok:<job id> cluster/slurm/reconstruct_case_merge.sbatch --source ct

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

uv run --group vision python scripts/vision/reconstruct_case.py --case "$CASE_DIR" --source ct \
  --part "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT" "$@"
