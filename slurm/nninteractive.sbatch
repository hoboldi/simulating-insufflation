#!/bin/bash
#SBATCH --job-name=track_b_nnint
#SBATCH --partition=students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/logs/nnint-%A.out
#SBATCH --error=outputs/logs/nnint-%A.err
set -eu
umask 077
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR="$PWD/outputs/track_b/mpl" TORCH_HOME="$PWD/outputs/track_b/torch"
echo '72d0ab9e82da353b590aab0983d2f172bcec3de7f7d74f9ea3479a1d5c08442a  outputs/track_b/models/nnInteractive_v2.0/fold_0/checkpoint_final.pth' | sha256sum -c -
module=scripts.predict_compartment
if [[ ${2:-} == refined ]]; then module=scripts.refine_inference; fi
outputs/track_b/nnint_env/bin/python -m "$module" "${1:?case ID required}"
