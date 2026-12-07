#!/bin/bash
#SBATCH --job-name=unproject-to-ct
#SBATCH --output=logs/%x-%A.out     # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:RTX3090:1
# Submit from the repo root:
#   CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/unproject_to_ct.sbatch [--frame clip:frame ...]

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"
[[ -f third_party/depth-anything-3/pyproject.toml ]] \
  || { echo "DA3 clone missing: set it up as in third_party/README.md" >&2; exit 1; }

# cv2 is in the vision group; plain `uv run` would only sync the default (dev) group
uv run --group vision python scripts/vision/unproject_to_ct.py --case "$CASE_DIR" "$@"
