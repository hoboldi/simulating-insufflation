#!/bin/bash
# Stage 6 (C3 + C4) in one job: real pig with contact, evaluation, variant A with contact, figures, viewer files.
# Usage: sbatch slurm/bano_contact_chain.sbatch [extra bano_sim.py flags for both runs]
#   e.g. sbatch --export=ALL,MAIN=full_contact_g,VARA=full_contact_g_pvisc slurm/bano_contact_chain.sbatch --gravity-steps contact
#SBATCH --job-name=bano_contact
#SBATCH --output=outputs/bano03/logs/contact-%A.out
#SBATCH --error=outputs/bano03/logs/contact-%A.err
#SBATCH --time=0-04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

cd "$SLURM_SUBMIT_DIR"
hostname
source ~/miniforge3/etc/profile.d/conda.sh
conda activate sofa
export OMP_NUM_THREADS=4
MESH=contact_coarse_smooth2
MAIN=${MAIN:-full_contact}
VARA=${VARA:-full_contact_pvisc}
PY=.venv/bin/python
sim() { python scripts/bano_sim.py "$@" 2>&1 | grep -v "^\[INFO\]"; }

echo "== C3: Bano with contact (12 mmHg on the free inner wall only)"
sim --mesh $MESH --steps full --contact --fp-iters 1 --name $MAIN "$@"
echo "== C4: evaluation"
$PY scripts/bano_eval.py sim --surfaces outputs/bano03/sim/$MAIN/surfaces_final.npz --name $MAIN
echo "== C4: variant A with contact (pressure also on the free viscera surface; deviation from Bano)"
sim --mesh $MESH --steps full --contact --pressure-on-viscera --reuse-gravity $MAIN --name $VARA "$@"
$PY scripts/bano_eval.py sim --surfaces outputs/bano03/sim/$VARA/surfaces_final.npz --name $VARA
echo "== figures, viewer files"
$PY scripts/bano_figures.py --run $MAIN || true
$PY scripts/bano_figures.py --run $VARA || true
$PY scripts/bano_pack_viewer.py --runs full_smooth2 full_smooth2_pvisc2 $MAIN $VARA || true
echo "done"
