#!/bin/bash
#SBATCH --job-name=video-vs-ct
#SBATCH --output=logs/%x-%A.out     # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A.err
#SBATCH --time=0-01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# CPU only: ray casting through the CT and H.264 encoding need no GPU.
# Submit from the repo root:
#   CASE_DIR=/path/to/<case>_training sbatch cluster/slurm/video_vs_ct.sbatch --run clip:first:last [--run ...]

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
: "${CASE_DIR:?set CASE_DIR to the <case>_training folder}"

uv run --no-sync python scripts/vision/video_vs_ct.py --case "$CASE_DIR" "$@"
