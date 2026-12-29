#!/bin/bash
#SBATCH --job-name=compartment
#SBATCH --partition=students
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/logs/compartment-%A.out
#SBATCH --error=outputs/logs/compartment-%A.err
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$1" in
 refined) .venv/bin/python -m scripts.export_refined "$2" ;;
 labels) .venv/bin/python -m scripts.refinement_labels "$2" ;;
 prepare) .venv/bin/python -m scripts.prepare_compartment "$2" ;;
 fallback|nninteractive) .venv/bin/python -m scripts.export_compartment "$1" "$2" ;;
 *) exit 2 ;;
esac
