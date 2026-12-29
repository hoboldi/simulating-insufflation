#!/bin/bash
#SBATCH --job-name=pre_baseline
#SBATCH --partition=students
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=outputs/logs/baseline-%A.out
#SBATCH --error=outputs/logs/baseline-%A.err
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.baseline "$@"
