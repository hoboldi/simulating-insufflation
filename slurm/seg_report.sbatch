#!/bin/sh
# Check the organ segmentation of one case. Usage: sbatch slurm/seg_report.sbatch [case_id]
#SBATCH --job-name=seg_report
#SBATCH --output=outputs/logs/seg_report-%A.out
#SBATCH --error=outputs/logs/seg_report-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

cd "$SLURM_SUBMIT_DIR"
.venv/bin/python scripts/seg_report.py "${1:-210914_animal_trial_03}" $2
