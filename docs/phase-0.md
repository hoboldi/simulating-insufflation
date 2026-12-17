# Phase 0: what was built and how it works

Status as of 2026-12-17: **Phase 0 (step 0 of `docs/context/pair-a-plan.md`) is done.** One pig loaded (pre CT, post CT, organ labels), the formats are understood, the debug interface shows CT plus segmentation, and Adrian has tested it in the browser (case switch, label highlight, organ meshes work).

Cluster paths, dataset folder names and per-case results are **not** in this file (rule: no internal details in git). They are in `docs/local/phase-0-findings.md` and `CLAUDE.local.md`. Read those too when you start again.

## 1. What exists

| File | Role |
|---|---|
| `insufflation/data.py` | Loads one case: CT volumes (`.nrrd`, HU, LPS mm), body surface meshes (`.obj`), h5 metadata, `T_pig_CT`. Retries corrupt reads (see pitfalls). |
| `insufflation/rough_regions.py` | Placeholder regions from HU thresholds: body, air inside the body, bone, largest gas component. Used for the gas cavity and the camera check. Not a segmentation. |
| `insufflation/segmentation.py` | Manual organ labels: finds the label export for a CT, loads all label layers, applies label-number fixes, computes quality statistics, builds organ surface meshes, writes the explanation shown in the viewer. |
| `insufflation/overview.py` | "Datenüberblick" tab: metadata tables, HU histogram, tracking per clip, camera-in-gas check. |
| `insufflation/viewer.py` | The debug interface (viser, in the browser). |
| `insufflation/logbuffer.py` | Keeps the process output in memory for the Logs tab. |
| `scripts/inspect_case.py` | Text summary of one case. |
| `scripts/seg_report.py` | Full segmentation check of one case, incl. the slow CT-copy check; fills the cache in `outputs/seg_checks/`. |
| `scripts/seg_layers.py` | Per-layer label diagnostics (volume, position, thickness, overlaps between layers). Labels only, no CT. This is how the numbering problems were found. |
| `slurm/*.sbatch` | One job script per tool above. Everything that loads a CT runs on a compute node. |

Python env: `uv` (`.venv`, Python 3.11). Main libraries: numpy, scipy, scikit-image, pynrrd, nibabel, h5py, trimesh, fast-simplification, plotly, viser 1.1.1.

## 2. How to start it again

```bash
# on the login node, from the repo root
sbatch slurm/viewer.sbatch 211116_animal_trial_10 8080                     # v2 (current)
sbatch slurm/viewer.sbatch 211116_animal_trial_10 8081 --classic --fill 3d # v1 (first version from 12.12.)
squeue -u $USER                                                            # node is in NODELIST
```

- The node and a ready-made tunnel command are at the top of `outputs/logs/viewer-<jobid>.out`. The viewer is up when the log says `viewer ready on port …`.
- On the laptop: `ssh -L 8080:<node>:8080 -L 8081:<node>:8081 <user>@vulcan`, then open http://localhost:8080. Alternative: VS Code panel **PORTS**, "Forward a Port", enter `<node>:8080`.
- The job ends after 4 h (`--time` in `slurm/viewer.sbatch`). Stop it earlier with `scancel <jobid>`.
- v2 offers the cases in `--cases` (default: case 10 and case 03). The start case loads first, the others load in the background. Pass `--case 210914_animal_trial_03` to start directly on case 03.
- Load times vary a lot with load on the shared data storage: about 30 s up to 4 min per case for the CTs. The segmentation of case 03 adds a few minutes on top, even with a cache.

Segmentation check / cache:

```bash
sbatch slurm/seg_report.sbatch 210914_animal_trial_03                  # incl. CT-copy check, ~20 min
sbatch slurm/seg_report.sbatch 210914_animal_trial_03 --no-copy-check  # only statistics -> cache, ~10 min
sbatch slurm/seg_layers.sbatch 210914_animal_trial_03                  # per-layer diagnostics, ~7 min
```

Outputs (all in `outputs/`, gitignored): `logs/` (Slurm logs), `seg_checks/<case>.json` (result of the CT-copy check), `seg_checks/<case>_stats.pkl` (label statistics, so the viewer does not recompute them), `seg_report_<case>.md`. If `analyze()` changes, raise `STATS_VERSION` in `segmentation.py` or delete the `.pkl`.

## 3. The interface (v2)

Tabs:

- **Viewer**
  - **Fall**: switch case (10 ⇄ 03). Everything that depends on the case is rebuilt: scene, sliders, overview, segmentation tab.
  - **CT slices**: pre/post, window, three slice sliders, **Overlay** (organ labels / threshold regions / off), **Label hervorheben** (colours only this label and moves the slices to its centroid, with an info line: volume, thickness, layers), opacity, optional slices in 3D.
  - **Meshes**: body surface pre/post, largest gas component, tracked camera positions (green = in the gas, red = not).
  - **Organe in 3D**: organ surfaces from the labels for pre or post, by group (arteries, veins, organs, wall/diaphragm, collective labels). Computed on first use (~1 min).
- **Ansicht**: orientation (standing / supine / prone) and fixed camera views.
- **Segmentierung**: source, classes, wall/diaphragm, quality table, applied fixes, what is missing for Bano.
- **Datenüberblick**: CT and video/tracking tables, camera-vs-post-CT check, HU histogram, tracking per clip, raw `ct.json` and h5 attributes.
- **Logs**: the viewer's own output and all Slurm logs in `outputs/logs/`.

v1 (`--classic`) is the first version: light theme, no case switch, no labels, 3D gas fill (misses the cavity if it leaks).

## 4. How it works

**Coordinates.** CT and body meshes are in DICOM patient space (LPS, mm), one frame per scan. Pre and post are **not** registered to each other (that is step 4), so they only overlap roughly in 3D. The scene is in metres. Tracked camera poses (h5 `T_cam_pig`) are placed into the **post** CT with `p_lps = inv(diag(-0.001, 0.001, 0.001, 1)) @ T_pig_CT @ p_pig`.

**Threshold regions** (`rough_regions.py`, own assumptions): CT downsampled by 4×4×3; tissue > −500 HU, largest component = body; enclosed air is filled in (3D plus slice by slice along all three axes, so a cavity that leaks through a trocar is still found); air < −900 HU inside the body; largest air component = gas cavity → surface by marching cubes.

**Camera check.** Every 25th tracked frame; position in the post CT; looked up in the threshold labels and in the raw HU. Expectation: almost all positions in the gas. This tests the registration and the gas mask together.

**Organ labels** (`segmentation.py`):
1. *Matching:* a label export belongs to a CT if grid size and origin are identical (±0.6 mm). Folder names are not used, they are inconsistent.
2. *Reading:* ImFusion MetaImage (`.mhd/.raw`, zlib) via our own reader, NIfTI via nibabel, both converted to the index order of our CT. Per scan there are several **layers** (separate files): the same structure can appear in more than one layer, in different versions.
3. *Alignment check:* the CT copy stored next to the labels is compared with our CT (correlation, also against a mirrored axis). For case 03: r = 0.99 vs 0.33 mirrored → same geometry.
4. *Fixes:* `FIXES` renames label numbers per case, phase and layer, where volume, position and thickness clearly show that a number means something else (`FIX_NOTES` explains why). This is **our interpretation**, not confirmed by the annotator. Virtual labels 40–42 hold collective labels and variants.
5. *Statistics per label* (union over layers): volume, thickness ≈ 2·V/A, HU median, number of connected parts, gaps between slices, centroid; plus rule-based flags (left/right side, pre/post volume of solid organs, tiny or fragmented labels).
6. *Meshes:* per label, marching cubes on a 2× downsampled mask, decimated to ≤ 40k faces.

## 5. Findings in short (details in the local file)

- The organ labels exist for most cases, but **not for case 10**. Case 03 has pre and post and is the working case for now.
- Classes: arteries, veins, oesophagus, **diaphragm**, **abdominal wall**, liver, spleen, pancreas, kidneys, rectum (plus ureters in some scans).
- Visual check (Adrian): wall good, diaphragm so-so, oesophagus poor → Phase 1 refines the labels with nnInteractive.
- Label numbers are **not consistent** between exports (case 03 pre: 22/23/24 rotated) and there are collective labels/variants in extra layers. Fixed for case 03, must be checked for every new case (`scripts/seg_layers.py`).
- For Bano missing: stomach, bowel (except rectum), **lungs and heart**. The abdominal-viscera block and the thoracic viscera have to be built by us (step 1).

**Visual check of the case 03 labels by Adrian (2026-12-17):** abdominal wall (24) quite good, diaphragm (23) so-so, oesophagus (22) not good. So the existing labels are not good enough as they are for building Bano's regions.

**Decision for Phase 1 (per Max, as reported by Adrian):** step 1 (regions) uses **nnInteractive** (interactive 3D segmentation) to fix and complete the segmentation (e.g. diaphragm, missing lungs/heart and abdominal viscera). This will be planned in a new chat, starting from this file.

## 6. Pitfalls we hit

- **`np.take` on Fortran-ordered arrays is ~8 s per slice** (label and CT arrays are Fortran-ordered). Use basic slicing (`take_slice` in `viewer.py`). Symptom: the viewer stops reacting.
- **Long callbacks block the interface.** viser runs callbacks in a thread pool, and refresh/case switch hold one lock. Anything slow inside them freezes all checkboxes. Do heavy work before the server starts, or in the background loader.
- **The shared data storage is sometimes slow and once returned a corrupt read** (`zlib: incorrect data check`). `load_ct` retries 3×. Reading one CT took 10 s to 4 min.
- **The CT-copy check is slow** (it reads another ~700 MB per scan), so only `seg_report.py` runs it; the viewer reads the stored result.
- Never load CTs on the login node (12 GB RAM). A case needs ~7 GB in the viewer.
- Check `viewer-<id>.out` for `Traceback` after every restart.

## 7. Next steps (Phase 1)

1. Ask Max (questions in the local file).
2. Step 1 with **nnInteractive** (new chat): set it up on the cluster, refine/complete the labels of case 03 (diaphragm, lungs, heart, abdominal viscera), load the result into the viewer, then build Bano's regions (wall incl. skin, abdominal-viscera block, thoracic viscera, diaphragm).
3. Decide SOFA vs. Newton before meshing (step 2).
4. Make the viewer start faster (cache the loaded volumes, e.g. as `.npy` in `outputs/`).

## 8. Branches and parallel work (from Phase 1 on)

Phase 0 is the shared base for both people. Phase 1 splits into two tracks (`docs/context/pair-a-plan.md`), each on its own branch:

| Branch | Content | Who |
|---|---|---|
| `simulation` | Phase 0 (this file) and later the merged result of both tracks. No direct Phase 1 work here. | both |
| `sim-phase1-track-a` | Steps 1 to 3: regions, meshing, simulation setup. Branched from `simulation`. | Adrian |
| `sim-phase1-track-b` | Steps 4 to 6: CT registration, ground truth + metric, evaluation script. Branched from `simulation`. | Daria |

At the end of Phase 1 both track branches are merged back into `simulation` (via PR), then Phase 2 (step 7, first end-to-end run) starts from there.

Rules so the two tracks (and several Claude windows) do not get in each other's way:

- **One folder per branch (git worktree).** Each Claude window works in its own worktree, never two windows in the same folder on different branches. Example: `git worktree add ../simulating-insufflation-track-a sim-phase1-track-a`. Gitignored files are not copied: in a new worktree link `CLAUDE.local.md` and `docs/local/` from the main checkout and run `uv sync`.
- **Own docs per track:** `docs/phase-1-track-a.md` / `docs/phase-1-track-b.md` (local findings: `docs/local/phase-1-track-a-findings.md` etc.). This file (`phase-0.md`) is only changed on `simulation`.
- **Own code per track:** new modules instead of editing shared ones, e.g. `insufflation/regions.py`, `insufflation/meshing.py`, `insufflation/sim/` (track A) and `insufflation/registration.py`, `insufflation/evaluation.py` (track B). Changes to shared files (`data.py`, `segmentation.py`, `viewer.py`, `pyproject.toml`/`uv.lock`) are kept small, in their own commits, and mentioned to the other person, since they are where merge conflicts happen.
- **Viewer:** each track adds its own tab/layers to the viewer in a separate function, so both can be merged without touching the same lines.
- **Fixes to Phase 0 code** that both need go onto `simulation` first, then each track pulls them in (`git merge simulation`).
- **Shared interface between the tracks** (agree early): track A delivers meshes (surface per region, in pre-CT LPS mm), track B's evaluation takes a mesh and returns error numbers. Format as an assumption for now: `.obj`/`.vtk` files in `outputs/`, not in git.
