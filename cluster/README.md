# cluster

The data stays on the chair's cluster: code goes there with git, data never comes back.

1. `git clone` the repo on the cluster, then `uv sync --group vision`.
2. `cp configs/paths.example.yaml configs/paths.yaml` and set `data_root`.
3. Submit with `sbatch cluster/slurm/job.sbatch scripts/vision/run_depth.py --cohort porcine --case P01`.

Logs go to `logs/<job>_<id>.out`; results to `outputs/`. Only small figures/metrics come back to the laptop.
