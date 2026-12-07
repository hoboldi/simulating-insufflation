# Simulating insufflation

Simulate how the abdomen changes under insufflation, starting from the pre-insufflation CT. Compare the result with
real post-insufflation CTs (porcine), then use the laparoscope video to make the simulation patient-specific.

- **Pair A, simulation:** FEM, following Bano et al. 2012, plus NVIDIA Newton
- **Pair B, 3D vision:** depth from laparoscopic video, reconstruction in the CT frame, video ↔ CT

See [docs/plan.md](docs/plan.md) for the steps and [docs/data.md](docs/data.md) for the data.

## Layout

```
configs/            YAML configs: paths (per machine), data cohorts, vision, simulation
data/               gitignored; one symlink per case on the cluster (see data/README.md)
docs/               plan, data notes, week-1 reading notes
kick-off/           kick-off slides (Marp) and manim animations
notebooks/          exploration, per pair
src/insufflation/
  paths.py          where the data and outputs are
  data/             cases, CT, segmentations, video, tracked poses
  geometry/         pinhole camera, frames/transforms, depth <-> 3D
  vision/           Pair B
    depth/          mono (Depth Anything 3), stereo (FoundationStereo), metric scale
    reconstruction/ fuse posed depth into the CT frame, extract surfaces
    registration/   video <-> CT alignment
  simulation/       Pair A: mesh, materials, insufflation
  evaluation/       metrics against the post-insufflation CT, sanity checks
  viz/              video <-> CT visualiser, plots
scripts/            entry points (scripts/vision, scripts/simulation)
cluster/            SLURM job template and cluster workflow
third_party/        gitignored clones of external model repos
tests/
outputs/ logs/      gitignored run results and job logs
reports/            final report and figures
```

## Setup

```bash
uv sync                       # core + dev
uv sync --group vision        # on the cluster (torch, Depth Anything 3; xformers/gsplat on Linux only)
uv sync --group kickoff       # slides/animations (needs: brew install cairo pkgconf)
cp configs/paths.example.yaml configs/paths.yaml   # then set data_root
uv run pytest
```

`kickoff` and `vision` can't be synced together (manim and DA3 need different `decorator` versions).
On macOS, set `KMP_DUPLICATE_LIB_OK=TRUE` before importing DA3 (torch and pycolmap each ship their own `libomp`).

## Conventions

- Units are mm, as in the CT. `T_a_b` maps points from frame `b` to frame `a` (`p_a = T_a_b @ p_b`).
  Frames: `ct`, `tracker`, `marker`, `cam` (OpenCV). See `src/insufflation/geometry/__init__.py`.
- Data and results never go into git. Only code, configs, docs and small figures do.
- Code reused from a notebook moves into `src/insufflation/`. Scripts stay thin.
