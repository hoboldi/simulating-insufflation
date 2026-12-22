# Phase 1, track A: Bano et al. 2012 end to end on one pig

Branch `sim-phase1-track-a`. Method and how to run it. No data, no per-case numbers, no images here: those are in
`docs/local/bano-case03-report.md` and `docs/local/phase-1-track-a-findings.md` (gitignored).

Status (2026-12-22): see the table at the end. All parameters: `configs/bano_case03.yaml`.
All outputs: `outputs/bano03/` (gitignored).

## Environments

| Env | For | How |
|---|---|---|
| `.venv` (uv, Python 3.11) | data, regions post-processing, evaluation, viewer | `uv sync` |
| `~/envs/nnint` (uv venv, Python 3.11) | nnInteractive | `uv venv -p 3.11 ~/envs/nnint`; torch 2.8.0 + torchvision 0.23.0 from `https://download.pytorch.org/whl/cu126` (not 2.9.x); `uv pip install nninteractive` |
| conda `sofa` (Miniforge in `~/miniforge3`) | SOFA 26.06 | `conda create -n sofa -c conda-forge python=3.12 sofa-app=26.06 sofa-python3=26.06 numpy scipy pyyaml` |
| conda `mesh` | CGAL meshing (pygalmesh) | `conda create -n mesh -c conda-forge pygalmesh trimesh scikit-image scipy meshio pyyaml` (no Python pin: pygalmesh does not resolve with 3.12) |

The nnInteractive model weights (`nnInteractive_v2.0`, in `~/.nninteractive`) are licensed **CC BY-NC-SA 4.0**
(non-commercial use only).

SOFA: always activate the env (or set `SOFA_ROOT=$CONDA_PREFIX SOFAPYTHON3_ROOT=$CONDA_PREFIX`), otherwise SOFA loads
its libraries twice.

The envs exchange data only through files in `outputs/bano03/` (`.npz`, `.npy`, `.json`).

## Stage 0: cache

`scripts/bano_prepare.py` (uv env, ~2 min): pre and post CT as `.npy`, plus a **work grid** (CT / `work_factor`,
about 2 mm) with body mask, table mask and BM labels 22–30 (max-pooled so thin labels survive).
Body mask = HU > -500, largest component, holes filled in 3D and slice by slice (`rough_regions.fill_body`).

## Stage 1: regions (`insufflation/regions.py`, `scripts/bano_regions.py`, `scripts/bano_nnint.py`)

nnInteractive runs as a small server in a GPU job (`slurm/bano_nnint.sbatch serve`): the model stays loaded, and
`scripts/bano_regions.py request --phase pre --region X` drops a request file and waits (about 30 s per region).
Prompts are JSON files in `outputs/bano03/prompts/<phase>_<region>.json` (voxel indices of the full CT grid; kept
out of git because the repo is public). Each object of a prompt file is segmented on its own and the region is the
union. Image passed as is (x, y, z order, HU, no normalisation).

Regions on the **pre** CT:
- abdominal block = nnInteractive "abdominal_viscera" + bowel gas touching it, closed (3 mm), holes filled, kept
  at least `min_wall_mm` from the skin. Kidneys included (assumption, task).
- thoracic block = nnInteractive "lungs" + "heart", closed (6 mm), holes filled.
- diaphragm = a sheet of `diaphragm_mm` in the middle of the gap between the blocks (voxels with
  |d_abdo − d_thorax| ≤ t/2 + half a voxel, where both distances ≤ 12 mm); the rest of the gap goes to the nearer block.
  Where the blocks touch, the sheet is carved from the thoracic side. Own design; BM label 23 is only compared.
- wall = body minus the rest (skin, muscle, ribs, spine). Wall islands are given to their neighbour region.

Checks (`check_regions`): volumes; one component per region; no unassigned body voxels; abdominal and thoracic
blocks never 6-adjacent (diaphragm separates them); cavity never touches the outside; overlap with BM 23/24/25;
depth of BM 24 voxels inside our cavity (inner wall surface check). Images: `outputs/bano03/png/regions_pre*.png`.

**Post** CT (evaluation only, never used for the simulation): nnInteractive "abdominal_viscera" block; gas cavity =
largest component below -900 HU inside the body; abdominal cavity = gas cavity ∪ viscera, closed and filled.

Loop that was used: write prompts, `request`, `show` (axial/coronal/sagittal PNGs), look, add prompts.
`scripts/bano_slice.py` renders one slice with index ticks to pick prompt coordinates.

## How to run (whole chain)

See `scripts/bano_all.sh` (added at the end of the chain).

## Status

| Stage | State |
|---|---|
| 0 cache | done |
| 1 regions | done for pre (all checks pass) and post (evaluation masks) |
| 2 evaluation | done: registration, metric, baseline (`insufflation/quick_eval.py`, `scripts/bano_eval.py`) |
| 3 meshes | open |
| 4 simulation | open |
| 5 viewer, report | open |

## Stage 2: quick evaluation (`insufflation/quick_eval.py`, `scripts/bano_eval.py`)

Kept small so track B's evaluation can replace it.
- `register`: rigid post -> pre, trimmed point-to-point ICP (90 % closest pairs) on bone (HU > 200) of the spine
  (posterior half, within 30 mm of the body midline) and the pelvis (posterior half, within 90 mm of the midline,
  z from 80 mm below to 40 mm above the caudal end of the abdominal block). Skin, ribs and front wall are not used.
  Reports residuals and writes an overlay PNG.
- `surfaces`: ground truth = marching cubes of the post masks (body, abdominal cavity, viscera), moved into the pre
  frame. Baseline = the same surfaces from the pre regions (inner wall = viscera surface in pre, no gas).
- Metric (Bano): per simulated vertex, distance to the closest point of a dense GT point cloud (vertices + 1 sample
  per mm²); mean, SD, quartiles. Reverse direction as an extra. Only vertices inside the evaluation z-range count
  (caudal end of the abdominal block to the cranial end of the thoracic block, 20 mm away from either scan end), so
  cut faces and legs/head are excluded.
- Gas volume = volume(inner wall surface) − volume(viscera surface). Front lift = most anterior skin point near the
  midline (±20 mm), per z-bin over the abdominal block, pre minus result.
- `baseline` evaluates the unchanged pre surfaces ("do nothing"); `sim` evaluates a simulated `surfaces.npz`
  (keys `<name>_v`, `<name>_f` for skin, inner_wall, abdominal_viscera, pre LPS mm).
