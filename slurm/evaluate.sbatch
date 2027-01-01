#!/bin/bash
#SBATCH --job-name=track_b_eval
#SBATCH --partition=students
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --array=0-1
#SBATCH --output=outputs/logs/evaluate-%A_%a.out
#SBATCH --error=outputs/logs/evaluate-%A_%a.err
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cases=(210914_animal_trial_03 211116_animal_trial_10)
.venv/bin/python -m scripts.evaluate --case "${cases[$SLURM_ARRAY_TASK_ID]}" "$@"
