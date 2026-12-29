#!/bin/bash
#SBATCH --job-name=track_b_masks
#SBATCH --output=outputs/logs/masks-%A.out
#SBATCH --error=outputs/logs/masks-%A.err
#SBATCH --partition=students
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.prepare_ground_truth --case "${1:?case ID required}"
