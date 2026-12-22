#!/bin/bash
# Repeat the whole Bano chain for case 03 from the saved prompts (outputs/bano03/prompts/*.json).
# Run from the repo root on a compute node (not vulcan). nnInteractive needs a GPU: either run this script inside a
# GPU job, or start the server first (sbatch slurm/bano_nnint.sbatch serve --hours 1) and pass --server.
#   bash scripts/bano_all.sh [--server] [--skip-seg] [--mesh tied_coarse_smooth2] [--name full_smooth2]
set -euo pipefail
SERVER=0; SKIPSEG=0; MESH=tied_coarse_smooth2; NAME=full_smooth2
while [ $# -gt 0 ]; do case "$1" in --server) SERVER=1;; --skip-seg) SKIPSEG=1;; --mesh) MESH=$2; shift;; --name) NAME=$2; shift;; esac; shift; done
PY=.venv/bin/python
source ~/miniforge3/etc/profile.d/conda.sh

echo "== stage 0: cache"; $PY scripts/bano_prepare.py
if [ $SKIPSEG = 0 ]; then
  echo "== stage 1: nnInteractive"
  if [ $SERVER = 1 ]; then
    for r in pre:abdominal_viscera pre:lungs pre:heart post:abdominal_viscera; do
      $PY scripts/bano_regions.py request --phase ${r%%:*} --region ${r##*:}; done
  else
    ~/envs/nnint/bin/python scripts/bano_nnint.py run --phase pre --regions abdominal_viscera lungs heart
    ~/envs/nnint/bin/python scripts/bano_nnint.py run --phase post --regions abdominal_viscera
  fi
fi
echo "== stage 1+2: regions, registration (the post masks use it for the pelvic limit), evaluation surfaces"
$PY scripts/bano_regions.py build; $PY scripts/bano_eval.py register; $PY scripts/bano_regions.py build_post
$PY scripts/bano_eval.py surfaces; $PY scripts/bano_eval.py baseline
echo "== stage 3: meshes"
conda activate mesh
python scripts/bano_mesh.py --variant tied --level coarse --synthetic
python scripts/bano_mesh.py --variant tied --level ${MESH#tied_}
conda deactivate
echo "== stage 4: simulation"
conda activate sofa
python scripts/bano_sim.py --mesh synthetic_tied_coarse --steps pressure --name synth_pressure
python scripts/bano_sim.py --mesh $MESH --steps full --name $NAME --fp-iters 1
conda deactivate
echo "== stage 5: evaluation of the run, viewer files"
$PY scripts/bano_eval.py sim --surfaces outputs/bano03/sim/$NAME/surfaces_final.npz --name $NAME
$PY scripts/bano_figures.py --run $NAME
$PY scripts/bano_pack_viewer.py --runs $NAME
echo "done. Viewer: $PY -m insufflation.bano_viewer --port 8082"
