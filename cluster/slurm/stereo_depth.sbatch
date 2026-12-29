#!/bin/bash
#SBATCH --job-name=stereo-depth
#SBATCH --output=logs/%x-%A.out     # relative to the submit dir: submit from the repo root
#SBATCH --error=logs/%x-%A.err
#SBATCH --time=0-00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:RTX3090:1        # ViT-L FoundationStereo at full HD wants a 24 GB GPU; the demo pair fits smaller ones
# Submit from the repo root (arguments go to scripts/vision/stereo_depth.py):
#   sbatch cluster/slurm/stereo_depth.sbatch                                   # FoundationStereo's demo pair
#   sbatch --job-name=stereo-<case> cluster/slurm/stereo_depth.sbatch \
#       --left-dir <frames>/left --right-dir <frames>/right --calib <calib.yaml> --name human/<case> --every 25
# Python: the project env (uv, vision group) by default. Until that runs on the IFL GPUs (docs/stereo-depth.md),
# point STEREO_PYTHON at FoundationStereo's own tested venv:
#   STEREO_PYTHON=$HOME/fstereo/FoundationStereo/.venv/bin/python sbatch cluster/slurm/stereo_depth.sbatch

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
[[ -f third_party/FoundationStereo/core/foundation_stereo.py ]] \
  || { echo "FoundationStereo submodule missing: see third_party/README.md" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [[ -n "${STEREO_PYTHON:-}" ]]; then
  PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" "$STEREO_PYTHON" scripts/vision/stereo_depth.py "$@"
else
  uv run --no-sync python scripts/vision/stereo_depth.py "$@"
fi
