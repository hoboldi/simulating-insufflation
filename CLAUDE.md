# Simulating insufflation (simulation part / Pair A)

Simulate how the abdomen deforms during CO2 insufflation, starting from the pre-insufflation CT, and compare against real post-insufflation CTs (16 pigs). First milestone: reproduce Bano et al. 2012.

## Context to read first

- `docs/context/project-overview.md`: goal, data, steps.
- `docs/context/pair-a-plan.md`: work plan for the simulation pair (phases, dependencies, who does what).
- `docs/context/bano-2012.md`: the method we reproduce (segmentation, meshes, E/nu values, inverse gravity, 12 mmHg pressure, evaluation metrics).
- `docs/context/dejavu-2017.md`: FEM organ model setup, implicit Euler, attachments, image coupling.
- `docs/context/endogsim.md`: material point method vs. FEM.
- `docs/phase-0.md`: what has been built so far (debug interface, segmentation loading), how to start it, how it works, pitfalls, next steps. **Read this first when resuming.** Section 8 explains the branches (`simulation` = Phase 0 base, `sim-phase1-track-a` / `sim-phase1-track-b`) and how to work in parallel.
- `CLAUDE.local.md` (not in git, if present): cluster paths and dataset format details.
- `docs/local/phase-0-findings.md` (not in git, if present): per-case results, label folder mapping, open questions for Max.

## Rules

- **Data never goes into this repo.** No CT volumes, videos, h5 files, meshes from patient/animal data, or images rendered from them. Keep outputs in `outputs/` (gitignored) or outside the repo.
- Never print binary files (`.h5`, `.nrrd`, `.mp4`, `.obj`) to the terminal. Use h5py, pynrrd/SimpleITK, ffprobe, trimesh.
- The login node is not for compute. Heavy jobs (large volume processing, simulation, training) go through Slurm (`sbatch`).
- Ask before `rm`, `scp`, `sbatch`, pushing, or anything that uploads data.
- Work on a personal branch, never push to `main` directly.
- Keep claims in docs and slides grounded in the papers. Mark own assumptions as assumptions.
