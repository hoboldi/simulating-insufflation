#!/bin/sh
# Debug interface on a compute node. Usage: sbatch [-w node] slurm/viewer.sbatch [case_id] [port] [extra viewer flags, e.g. --classic]
# Then: look up the node in outputs/logs/viewer-<jobid>.out and on your laptop run
#   ssh -L 8080:<node>:<port> <user>@vulcan     and open http://localhost:8080
# Stop with: scancel <jobid>
#SBATCH --job-name=insuff_viewer
#SBATCH --output=outputs/logs/viewer-%A.out
#SBATCH --error=outputs/logs/viewer-%A.err
#SBATCH --time=0-04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

cd "$SLURM_SUBMIT_DIR"
PORT="${2:-8080}"
echo "node: $(hostname)  port: $PORT"
echo "tunnel: ssh -L 8080:$(hostname):$PORT $USER@vulcan  ->  http://localhost:8080"
CASE="${1:-211116_animal_trial_10}"
[ $# -ge 2 ] && shift 2 || shift $#
.venv/bin/python -m insufflation.viewer --case "$CASE" --port "$PORT" "$@"
