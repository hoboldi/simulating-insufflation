#!/bin/bash
# Full chain of one more case with exactly the final settings of case 03 (checks.json of sc_gravity, nw_tied, sc_contact,
# sc_contact_A; same run names in <out dir of the case>). Needs the frozen masks and the two meshes *_coarse_smooth4_iw.
# Usage (login shell, repo root; DRY=1 only prints):
#   bash slurm/bano_case_chain.sh runs 10                      gravity -> Bano, variant A; bonded run in parallel
#   bash slurm/bano_case_chain.sh eval 10 <G> <T> <B> <A>      evaluation after the four jobs (also of failed ones), last job
# The contact runs start only if gravity passed the 1 mm rule or missed it slightly (scripts/bano_gate.py). No step is
# repeated or changed if it fails.
set -e
WHAT=$1
NO=$2
export BANO_CONFIG=configs/bano_case$NO.yaml BANO_OUT=outputs/bano$NO
[ -f "$BANO_CONFIG" ] && [ -d "$BANO_OUT/final_masks" ] || { echo "case $NO is not ready"; exit 1; }
run() { if [ -n "$DRY" ]; then echo "sbatch $*" >&2; echo 1; else sbatch --parsable "$@"; fi; }
step() { run --job-name="b${NO}_$1" --output="$BANO_OUT/logs/step-%A.out" --error="$BANO_OUT/logs/step-%A.err" "${@:2}"; }
eva() { run --job-name="b${NO}_$1" --output="$BANO_OUT/logs/eval-%A.out" --error="$BANO_OUT/logs/eval-%A.err" "${@:2}"; }
S=slurm/bano_step.sbatch
V=slurm/bano_eval.sbatch
C="--mesh contact_coarse_smooth4_iw --contact --contact-correction linear --contact-nodes 1000 --collision-dist 1.0 --contact-models-wall Triangle,Point --contact-models-visc Triangle,Point --rayleigh-mass 10 --contact-dist 1.0 --dt 0.01 --contact-ridge-deg 3 --repair-start --threads 12"
F="$C --steps full --reuse-gravity sc_gravity --ramp 2 --settle 10 --stop-motion 0.1"
# time limits: 5 x and more of what case 03 needed (4 h contact runs, 15 min bonded); shorter limits start earlier in a full queue
if [ "$WHAT" = runs ]; then
  G=$(step gravity $GRAVITY_NODE -c 12 --mem=16G -t 3-00:00:00 $S gravity sc_gravity $C --steps gravity --gravity-steps contact --gravity-ramp 3 --gravity-settle 2 --gravity-start ct --fp-iters 1 --stop-speed 0.2 --gravity-stop-motion 0.1)
  T=$(step bonded -t 3:00:00 $S full nw_tied --mesh tied_coarse_smooth4_iw --steps full --settle 10 --fp-iters 1 --gravity-settle 1.5 --stop-motion 0.1)
  D="-c 12 --mem=16G --kill-on-invalid-dep=yes -t 1-00:00:00 --dependency=afterok:$G"
  B=$(step bano $D $S full sc_contact $F)
  A=$(step varA $D $S full sc_contact_A $F --pressure-on-viscera)
  echo "gravity $G bonded $T bano $B variantA $A"
elif [ "$WHAT" = eval ]; then
  shift 2
  E0=$(eva ev_base $V baseline)
  E1=$(eva ev_grav --dependency=afterany:$1 $V gravity sc_gravity)
  E2=$(eva ev_bond --dependency=afterany:$2:$E0 $V run nw_tied)
  E3=$(eva ev_bano --dependency=afterany:$3:$E0 $V run sc_contact)
  E4=$(eva ev_varA --dependency=afterany:$4:$E3 $V run sc_contact_A)
  E5=$(eva ev_final --dependency=afterany:$E1:$E2:$E3:$E4 $V final)
  echo "baseline $E0 gravity $E1 bonded $E2 bano $E3 variantA $E4 final $E5"
fi
