#!/bin/sh
# Per-layer label diagnostics. Usage: sbatch slurm/seg_layers.sbatch [case_id]
#SBATCH --job-name=seg_layers
#SBATCH --output=outputs/logs/seg_layers-%A.out
#SBATCH --error=outputs/logs/seg_layers-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

cd "$SLURM_SUBMIT_DIR"
.venv/bin/python scripts/seg_layers.py "${1:-210914_animal_trial_03}"
