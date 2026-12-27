#!/bin/bash
# Evaluation on the frozen masks (short job). Results in outputs/bano03/eval_final/, report in report.md there.
# Usage: sbatch slurm/bano_eval.sbatch baseline                      surfaces + "do nothing" + table
#        sbatch --dependency=afterany:<job> slurm/bano_eval.sbatch run <name>        one run (also a failed one) + table
#        sbatch slurm/bano_eval.sbatch table                         only write the report again
#        sbatch slurm/bano_eval.sbatch final                         table + result block in the docs (last job)
#        sbatch --dependency=afterany:<job> slurm/bano_eval.sbatch gravity <name> [<contact job>]
#            diagnosis of the gravity step; if it failed, the waiting contact job is cancelled (it could never start)
#SBATCH --job-name=bano_eval
#SBATCH --output=outputs/bano03/logs/eval-%A.out
#SBATCH --error=outputs/bano03/logs/eval-%A.err
#SBATCH --time=0-01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

cd "$SLURM_SUBMIT_DIR" || exit 1
hostname
source ~/miniforge3/etc/profile.d/conda.sh
# conda crashed once at the start of a job (98149): try again before giving up
activate() { for _ in 1 2 3; do conda activate "$1"; [ "$CONDA_DEFAULT_ENV" = "$1" ] && return 0; sleep 20; done; exit 1; }
export OMP_NUM_THREADS=4
OUT=${BANO_OUT:-outputs/bano03}  # other case: export BANO_CONFIG and BANO_OUT, and pass --output / --error to sbatch
RC=0
case $1 in
  baseline)
    .venv/bin/python scripts/bano_eval.py surfaces --final || exit 1
    .venv/bin/python scripts/bano_eval.py baseline --final || exit 1
    ;;
  run)
    S=$OUT/sim/$2/surfaces_final.npz
    if [ -f "$S" ]; then
      .venv/bin/python scripts/bano_eval.py sim --final --surfaces "$S" --name "$2" || RC=1
      .venv/bin/python scripts/bano_eval.py sink --final --surfaces "$S" --name "$2" || RC=1
    else
      echo "no result of $2: only the state is reported"
    fi
    ;;
  table | final)
    ;;
  gravity)
    activate sofa
    if ! python scripts/bano_report.py gravity "$2"; then
      [ -n "$3" ] || exit 0
      echo "gravity step failed: cancelling the waiting job $3"
      scancel --state=PENDING "$3"
    elif [ -n "$3" ] && squeue -h -j "$3" -o %r | grep -q DependencyNeverSatisfied; then
      echo "the gravity job itself failed: cancelling the waiting job $3"
      scancel --state=PENDING "$3"
    fi
    exit 0
    ;;
  *)
    echo "unknown step $1"
    exit 1
    ;;
esac
activate sofa
python scripts/bano_report.py table || RC=1
if [ "$1" = final ]; then
  python scripts/bano_report.py docs || RC=1
  [ "$OUT" = outputs/bano03 ] || python scripts/bano_compare.py || RC=1  # table next to case 03 + diagnosis of failed runs
fi
exit $RC
