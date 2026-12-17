#!/bin/sh
# Step 0: text summary of one case. Usage: sbatch slurm/inspect_case.sbatch [case_id]
#SBATCH --job-name=inspect_case
#SBATCH --output=outputs/logs/inspect_case-%A.out
#SBATCH --error=outputs/logs/inspect_case-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

cd "$SLURM_SUBMIT_DIR"
.venv/bin/python scripts/inspect_case.py "${1:-211116_animal_trial_10}"
