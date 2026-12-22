#!/bin/sh
# nnInteractive for the Bano regions (GPU). Usage:
#   sbatch slurm/bano_nnint.sbatch serve --hours 3.5          # keep model loaded, process outputs/bano03/nnint_queue/*.req
#   sbatch slurm/bano_nnint.sbatch run --phase pre --regions abdominal_viscera lungs heart
#SBATCH --job-name=bano_nnint
#SBATCH --output=outputs/bano03/logs/nnint-%A.out
#SBATCH --error=outputs/bano03/logs/nnint-%A.err
#SBATCH --time=0-03:55:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

cd "$SLURM_SUBMIT_DIR"
hostname
~/envs/nnint/bin/python scripts/bano_nnint.py smoke
~/envs/nnint/bin/python scripts/bano_nnint.py "$@"
