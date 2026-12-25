#!/bin/bash
# Only for the last chain of case 03 (sc_gravity -> short tests -> sc_contact, sc_contact_A -> evaluation). Starts only if the
# gravity job did not end cleanly. A program crash (seen twice on corellia: conda 98149, gate script 98188) must not stop the
# chain; a gravity step that really failed its rule must. Changes no rule and no setting. Runs once.
# Usage: sbatch --dependency=afternotok:<gravity job> slurm/bano_rescue.sbatch <gravity job>      (DRY=1: only print)
#SBATCH --job-name=bano_rescue
#SBATCH --output=outputs/bano03/logs/rescue-%A.out
#SBATCH --error=outputs/bano03/logs/rescue-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
source ~/miniforge3/etc/profile.d/conda.sh
for _ in 1 2 3; do conda activate sofa; [ "$CONDA_DEFAULT_ENV" = sofa ] && break; sleep 20; done
NAME=${NAME:-sc_gravity}
D=outputs/bano03/sim/$NAME
ERR=outputs/bano03/logs/step-$1.err
run() { if [ -n "$DRY" ]; then echo "sbatch $*" >&2; echo 1; else sbatch --parsable "$@"; fi; }
K=--kill-on-invalid-dep=yes
C="--mesh contact_coarse_smooth4_iw --contact --contact-correction linear --contact-nodes 1000 --collision-dist 1.0 --contact-models-wall Triangle,Point --contact-models-visc Triangle,Point --rayleigh-mass 10 --contact-dist 1.0 --dt 0.01 --contact-ridge-deg 3 --repair-start --threads 12"
F="$C --steps full --reuse-gravity sc_gravity --ramp 2"
SB="-c 12 --mem=16G"
AFTER=
if [ -f "$D/result.npz" ]; then
  RC=139
  for _ in 1 2 3; do  # the gate again; 1 = really failed, above 1 = crashed
    [ "$RC" -gt 1 ] && { python scripts/bano_gate.py gravity "$NAME"; RC=$?; }
  done
  [ "$RC" = 0 ] || { echo "gravity really failed (exit code $RC): stop, nothing started"; exit 0; }
  echo "gravity is usable, only the gate had crashed: starting the rest of the chain"
elif grep -qE "Segmentation fault|core dumped|Bus error|Traceback" "$ERR" && ! grep -qE "AssertionError|STOP:" "$ERR" "$D/log.txt"; then
  echo "the gravity job crashed without a result: started again once"
  G=$(run $SB -t 3-00:00:00 slurm/bano_step.sbatch gravity sc_gravity $C --steps gravity --gravity-steps contact --gravity-ramp 3 --gravity-settle 2 --gravity-start ct --fp-iters 1 --stop-speed 0.2 --gravity-stop-motion 0.1)
  AFTER="afterok:$G"
else
  echo "gravity stopped by a check, or cancelled: stop, nothing started"
  exit 0
fi
T1=$(run $SB $K -t 12:00:00 ${AFTER:+--dependency=$AFTER} slurm/bano_step.sbatch full test_sc_bano $F --replay-from iw_contact_edge --replay-t 1.4 --duration 4.0)
T2=$(run $SB $K -t 12:00:00 ${AFTER:+--dependency=$AFTER} slurm/bano_step.sbatch full test_sc_A $F --replay-from iw_contact_edge_A --replay-t 1.4 --duration 4.0 --pressure-on-viscera)
DEP="--dependency=${AFTER:+$AFTER,}afterany:$T1:$T2"
B=$(run $SB $K -t 2-00:00:00 $DEP slurm/bano_step.sbatch full sc_contact $F --settle 10 --stop-motion 0.1)
A=$(run $SB $K -t 2-00:00:00 $DEP slurm/bano_step.sbatch full sc_contact_A $F --settle 10 --stop-motion 0.1 --pressure-on-viscera)
E0=$(run ${G:+--dependency=afterany:$G} slurm/bano_eval.sbatch gravity sc_gravity)
E2=$(run --dependency=afterany:$B slurm/bano_eval.sbatch run sc_contact)
E3=$(run --dependency=afterany:$A slurm/bano_eval.sbatch run sc_contact_A)
E4=$(run --dependency=afterany:$E0:$E2:$E3 slurm/bano_eval.sbatch final)
echo "submitted: gravity ${G:--} tests $T1 $T2 runs $B $A evaluation $E0 $E2 $E3 final $E4"
