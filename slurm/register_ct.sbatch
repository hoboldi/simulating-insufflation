#!/bin/bash
#SBATCH --job-name=track_b_register
#SBATCH --output=outputs/logs/register-%A.out
#SBATCH --error=outputs/logs/register-%A.err
#SBATCH --partition=students
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.register_ct --case "${1:?case ID required}"
.venv/bin/python -m scripts.check_registration --case "$1"
