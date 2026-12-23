#!/bin/bash
# One step of the chain, followed by its gate (scripts/bano_gate.py). The job fails if the gate fails, so later jobs
# with --dependency=afterok do not start.
# Usage: sbatch slurm/bano_step.sbatch mesh <labels suffix> <name tag> <variant:level> [<variant:level> ...]
#        sbatch slurm/bano_step.sbatch gravity <name> <bano_sim.py flags>
#        sbatch slurm/bano_step.sbatch full <name> <bano_sim.py flags>
#SBATCH --job-name=bano_step
#SBATCH --output=outputs/bano03/logs/step-%A.out
#SBATCH --error=outputs/bano03/logs/step-%A.err
#SBATCH --time=0-12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -o pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
hostname
source ~/miniforge3/etc/profile.d/conda.sh
export OMP_NUM_THREADS=4
STEP=$1
shift
if [ "$STEP" = mesh ]; then
  SUFFIX=$1
  TAG=$2
  shift 2
  conda activate mesh
  for v in "$@"; do
    python scripts/bano_mesh.py --variant "${v%%:*}" --level "${v##*:}" --labels-suffix "$SUFFIX" --tag "$TAG" || exit 1
    python scripts/bano_gate.py mesh "${v%%:*}_${v##*:}$TAG" --labels-suffix "$SUFFIX" || exit 1
  done
else
  NAME=$1
  shift
  conda activate sofa
  python scripts/bano_sim.py --name "$NAME" "$@" 2>&1 | { grep -v "^\[INFO\]" || true; }
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  python scripts/bano_gate.py "$STEP" "$NAME" || exit 1
fi
