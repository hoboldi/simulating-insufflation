#!/bin/bash
# SOFA simulation run (CPU). Usage: sbatch slurm/bano_sim.sbatch --mesh tied_coarse --steps full --name full_coarse
#SBATCH --job-name=bano_sim
#SBATCH --output=outputs/bano03/logs/sim-%A.out
#SBATCH --error=outputs/bano03/logs/sim-%A.err
#SBATCH --time=0-04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

cd "$SLURM_SUBMIT_DIR"
hostname
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sofa
export OMP_NUM_THREADS=4
python scripts/bano_sim.py "$@" 2>&1 | grep -v "^\[INFO\]"
