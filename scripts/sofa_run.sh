#!/bin/bash
# Run one bano_sim.py test on a compute node (short local tests; long runs: slurm/bano_sim.sbatch).
[ "$(hostname -s)" = vulcan ] && { echo "not on the login node"; exit 1; }
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sofa
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
python scripts/bano_sim.py "$@" 2>&1 | grep -v "^\[INFO\]"
