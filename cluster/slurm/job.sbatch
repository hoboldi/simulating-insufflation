#!/usr/bin/env bash
# Generic GPU job: sbatch cluster/slurm/job.sbatch <script.py> [args...]
# Adjust partition/qos/resources to the cluster.
#SBATCH --job-name=insuff
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
uv run --group vision "$@"
