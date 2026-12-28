# Phase 1, track A: Bano et al. 2012 end to end

Reproduces Bano et al. 2012 (`docs/context/bano-2012.md`) on two pigs of the ATLAS data (case 03 and case 10): pre CT -> masks -> mesh -> gravity ->
12 mmHg -> comparison with the real post CT. Branch `sim-phase1-track-a`.

**This repo is public.** No data, no images, no coordinates, no anatomy numbers and no result tables of single animals in this file. They are in `docs/local/` and
`outputs/` (both gitignored). [A] = own assumption.

# START HERE (state 2026-12-28)

Read this part first, then `docs/local/phase-1-track-a-handover.md` (result numbers, cluster details, how Adrian wants to work). The rest of this file is
method (stages 0 to 5) and history (stage 6, points 1 to 25); look things up there when needed.

## 1. Current state

- **Case 03 and case 10 are both finished.** No job is running or waiting, nothing has to be cleaned up.
- **For track B (Daria): `docs/handover-track-a.md`** (files, formats, results, new pig).
- **No contact run passes the strict rule.** In both cases Bano's model with contact and variant A FAILED the 1 mm rule, by one single viscera node per run.
- Case 03 is **closed** (Adrian): no further run and no further fix. For case 10 no fix and no repeat was allowed either. What comes next is Adrian's decision (section 8).
- **All contact runs are "usable"** (second, weaker state, see section 2). It was extended to the main runs after the results were known, so it never replaces the strict rule.
- Git: everything is committed locally, Adrian pushes. Experiments after the hand-over are on the branch `sim-viscera-experiments`, in its own worktree folder.

## 2. Final results

| Step | Run name | Case 03 | Case 10 |
|---|---|---|---|
| "Do nothing" (pre CT surfaces, reference) | `baseline_pre` | evaluated | evaluated |
| Bano, viscera bonded to the wall (no contact) | `nw_tied` | **passed** | **passed** |
| Gravity with contact | `sc_gravity` | **passed** | **passed** |
| Bano with contact | `sc_contact` | **FAILED** the 1 mm rule, usable | **FAILED** the 1 mm rule, usable |
| Variant A with contact (12 mmHg also on the viscera, deviation from Bano) | `sc_contact_A` | **FAILED** the 1 mm rule, usable | **FAILED** the 1 mm rule, usable |

**Two states per run** (`scripts/bano_two_states.py`, writes only `eval_final/states.md` and `.json`):
- **Strict pass:** the unchanged rule (section 7, rule 1).
- **Usable:** 12 mmHg reached, at rest, no inverted tets, at most 5 viscera nodes inside the wall (counted at any depth), none deeper than 3 mm. Before, this limit existed only for the
  gravity step. **It was extended to the main runs on 2026-12-28, after the results were known.** The bonded runs have no contact, so neither state judges their penetration.

All four failed runs reached 12 mmHg, came to rest and have no inverted tets in the final hold. Only one viscera node per run slipped through the wall during the pressure ramp:
- **Case 03:** the same node in both runs. A wall node close to it was already inside the viscera after the gravity step. Probably linked, not tested.
- **Case 10:** a different node in each run. After the slip, contact holds the node on the wrong side at exactly the contact distance. That distance is 1.0 mm, the same as the limit,
  so rounding decides about the rule. The slip itself is real, so the runs count as failed.

What the numbers show (numbers of failed runs describe the last state and are no valid result):
- Same order in both pigs: variant A is closest to the real post CT, then Bano with contact, then bonded.
- The viscera are the weak point. They sink much less than in the real CT. By the mean distance, no run of case 10 is clearly better for the viscera than "do nothing"; in case 03 only variant A is.
- The viscera mask is smaller in the post CT than in the pre CT in both cases. The simulation cannot lose this volume. This explains part of the error, how much is not known.
- Case 10 fits worse than case 03 overall. The reason is not tested.

**Tables with all numbers:** `outputs/bano10/eval_final/compare.md` (both cases side by side), `outputs/bano03/eval_final/report.md`, `outputs/bano10/eval_final/report.md`; copy in the local handover.

## 3. Where everything is

`NN` = `03` or `10`. Same structure and same run names in both folders.

| What | Path |
|---|---|
| Parameters | `configs/bano_caseNN.yaml`; coordinates read from the scans: `docs/local/bano_caseNN.local.yaml` (merged by `load_config`) |
| **Frozen masks** (read-only) | `outputs/banoNN/final_masks/`: `pre_labels.npz`, `post_eval.npz`, `pre_kidneys.npz`, `registration.json` |
| Checksums of the masks (in git) | `configs/banoNN_final_masks.sha256` |
| **Meshes** of the final runs | `outputs/banoNN/mesh/contact_coarse_smooth4_iw.npz` (contact), `tied_coarse_smooth4_iw.npz` (bonded), checks in the `.json` next to them |
| **Runs** | `outputs/banoNN/sim/<run>/`: `log.txt`, `checks.json` (all flags and settings), `result.npz` (states over time), `surfaces_final.npz`, `diag_*.json` |
| **Evaluation** on the frozen masks | `outputs/banoNN/eval_final/`: `report.md`, `report.json`, `result_<run>.json`, `sink_<run>.json`, `notes.md` (fixed text with the limitations) |
| Job logs | `outputs/banoNN/logs/step-<job>.out`, `eval-<job>.out` |
| Diagnosis of the viscera error, case 03 | `outputs/bano03/diagnosis/`, summary `docs/local/case03-diagnosis.md` |
| Overlays, wall thickness, table check | `outputs/banoNN/check/` |
| Older results on old masks (`eval/`) and older runs | only for the history; must not be mixed with `eval_final/` |

Check the masks: `(cd outputs/bano10/final_masks && sha256sum -c ../../../configs/bano10_final_masks.sha256)`, same with `03`.

**Debug viewer** (both cases, five views, reads saved files only): `.venv/bin/python -m insufflation.debug_viewer` (port 8083, Ports tab of VS Code); `--list` shows which data exists.
It ends with the session that started it.

## 4. How to submit jobs

Always from the repo root of this worktree, on Adrian's order only (section 7). The session needs no GPU; it must not run on the login node.

```bash
squeue --me                                             # sacct does not work on this cluster

# full chain of ONE NEW case NN with the final settings (needs its config, frozen masks + checksum file, and both meshes)
DRY=1 bash slurm/bano_case_chain.sh runs NN             # only prints the sbatch commands
bash slurm/bano_case_chain.sh runs NN                   # gravity -> Bano + variant A; bonded in parallel; prints the 4 job IDs
bash slurm/bano_case_chain.sh eval NN <gravity> <bonded> <bano> <variantA>   # evaluation after each run + last job (report, docs, table next to case 03)

# single steps of another case: choose the case with two variables and redirect the logs
export BANO_CONFIG=configs/bano_caseNN.yaml BANO_OUT=outputs/banoNN
LOG="--output=$BANO_OUT/logs/step-%A.out --error=$BANO_OUT/logs/step-%A.err"
sbatch $LOG slurm/bano_step.sbatch mesh _innerwall _iw contact:coarse_smooth4 tied:coarse_smooth4
sbatch $LOG slurm/bano_step.sbatch full <NEW run name> <bano_sim.py flags>

# write the report again (no simulation, about 20 s, conda env sofa, with BANO_CONFIG and BANO_OUT as above)
python scripts/bano_report.py table && python scripts/bano_report.py docs && python scripts/bano_compare.py    # bano_compare: not for case 03
```

- Without the two variables every script uses case 03.
- `slurm/bano_step.sbatch` runs one step and then its gate (`scripts/bano_gate.py`). A failed gate fails the job, so `afterok` stops the chain. Evaluations use `afterany` and also report failed runs.
- The exact flags of the final settings are in `slurm/bano_case_chain.sh`, and in `checks.json` of every run.
- Times with 12 CPUs, 16 GB: gravity 13 to 15 h, each contact run 2.5 to 4 h; bonded about 15 min with 4 CPUs. No GPU needed. Only nnInteractive needs one (`slurm/bano_nnint.sbatch`).
- Before the chain of a new case: `scripts/bano_same_params.py <config>` (same parameters as case 03), `scripts/bano_mask_check.py`, `scripts/bano_table_check.py` (gravity to the table, fixed strip on the table).
  The last job needs the markers `result caseNN` in this file and `result caseNN` / `compare banoNN` in the local findings (copy those of case 10). Segmentation steps: point 24.

## 5. Environments

`.venv` = data, evaluation, viewer; conda `sofa` = simulation, gate, report, compare; conda `mesh` = meshes; `~/envs/nnint` = nnInteractive. Conda: `source ~/miniforge3/etc/profile.d/conda.sh`.
How they were built: section "Environments" below.

## 6. Known pitfalls

**Jobs and files**
- **`bano_case_chain.sh runs 03` or `runs 10` would overwrite the final runs.** A run name that exists is overwritten without a question. Use a new name for every new run, and a new level name for every new mesh.
- While jobs run or wait, do not edit `scripts/`, `insufflation/`, `slurm/` or `configs/` in this worktree: jobs read the files when they start. Exception: `insufflation/debug_viewer.py`.
- `bano_eval.py` without `--final` uses the old masks and writes to `eval/`. Always use `--final`.
- A long time limit can hold a short job back for days in a full queue. Set about 5 x the expected time.
- conda or Python sometimes crashes at the start of a job. The batch files try again; a crash is not a failed rule. Read the log before judging.
- `docs/local/` is a link to the folder of the main checkout, so it is shared with the other worktrees. The git stash is shared too: never a bare `git stash`.
- The cluster has no backups.

**Simulation**
- The contact is point against triangle (both sides), plus wall edges on ridges. A node that is on the wrong side once is held there, at the contact distance.
- The contact distance (1.0 mm) equals the limit of the 1 mm rule: a node that slipped can end up a hair above or below it. So also look at which nodes are inside the wall at any depth.
- Every step, also gravity, must have the same contact settings. `prepare_contact` in `bano_sim.py` checks this.
- Wall nodes inside the viscera are reported, but are no pass rule. A run can pass with them.
- Short tests that restart from the shape of an old run can miss a slip that comes earlier in the ramp (happened in case 03).
- Surface nodes with fewer than 3 tets fold over; the mesh level `coarse_smooth4` repairs them. CGAL gives slightly different meshes each time, so never rebuild a mesh that a run uses.

**Segmentation**
- nnInteractive can count abdominal wall as viscera, also in two of three masks at the same place: check the wall thickness, not only the majority.
- Many points in one object can make the mask grow over the body or switch to one organ. Check the voxel count after each point.
- The table mask of the work grid holds only pieces of the board under the pig. `bano_table_check.py` finds the board in the CT itself.

## 7. Rules agreed with Adrian

**Pass rules (fixed before the results, not to be changed)**
1. A run passes only if it finished at full pressure, has no inverted tets in **any** step of the final hold, is at rest (99 % of the nodes moved less than 0.1 mm in the last 0.5 s) and, with contact, has
   **no viscera node more than 1 mm inside the wall**.
2. Gravity step: same 1 mm rule. If only this rule is missed, by at most 5 nodes, none deeper than 3 mm, no inverted tets, the following runs still start but are labelled "FAILED: gravity step".
3. Failed runs stay in the table, marked FAILED, with how far they got and why. They are never presented as valid results.

**Science**
4. The frozen masks of case 03 and case 10 are never changed. New masks need Adrian's approval (images) before they are frozen or simulated.
5. 12 mmHg, Bano's stiffness values and the settings stay the same for all cases. Nothing is changed because of a result; nothing is tuned towards the post CT.
6. The post CT and manual labels are never used for the pre masks or the simulation, only for evaluation. Each CT is judged alone: the boundary follows the inner side of the abdominal wall as visible in that CT.
   Volumes of pre and post are not forced to match.
7. Variant A is always marked as a deviation from Bano. Own assumptions are marked [A]. Claims stay grounded in the papers.
8. Case 10: the free air in the pre CT stays counted as viscera; free air and the opening in the abdominal wall are listed as limitations.
9. Case 03 is closed: no new simulation and no new fix.
10. If a step fails: short diagnosis from the saved states, no fix without approval.

**Working**
11. Nothing that patient or animal data can be read from goes into git: no CT, meshes, images, coordinates or numbers of single animals (`docs/local/` instead).
12. Ask before `rm`, `scp`, `sbatch`, pushing or any upload. An order for a job chain covers only that chain. **No push** unless Adrian says so; never to `main`.
13. Nothing heavy on the login node; anything above 8 GB goes through Slurm.
14. Commit locally on this branch. Update this file and the local findings with job IDs early, so the work survives a lost session.

## 8. Open, Adrian decides

- What to do about the contact that still loses single nodes: accept and report the failed runs as they are, or allow a new fix (then for a new run name, and not based on case 10 results).
- Whether a further case is run with the same settings.
- When to push the local commits and how the results go into the slides or the report.

---

# Method and history

Longer texts with numbers of the single animals were moved to the full private log, `docs/local/phase-1-track-a-log-full-2026-12-28.md`.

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

The envs exchange data only through files in the output folder of the case (`.npz`, `.npy`, `.json`).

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

**Pelvic limit** (`regions.pelvic_limit_z_mm`, added 2026-12-22): the abdominal blocks of both scans end at the
same axial plane, the cranial end of the pubic symphysis. It is read on the pre CT bone and mapped into the post CT
with the registration (so `register` runs before `build_post`). Reason: the pre prompts reached down the rectum, the
post ones did not, which gave a pre/post mismatch at the pelvis. Assumption, not from Bano.

**Post** CT (evaluation only, never used for the simulation): nnInteractive "abdominal_viscera" block; gas cavity =
largest component below -900 HU inside the body; abdominal cavity = gas cavity ∪ viscera, closed and filled.

Loop that was used: write prompts, `request`, `show` (axial/coronal/sagittal PNGs), look, add prompts.
`scripts/bano_slice.py` renders one slice with index ticks to pick prompt coordinates.

## How to run (whole chain)

**Old chain of the first day** (first masks, bonded only; the final chain is in START HERE, section 4). On a compute node, never on the login node, from the repo root:

```bash
bash scripts/bano_all.sh                 # inside a GPU job (nnInteractive runs in-process)
bash scripts/bano_all.sh --server        # with a running nnInteractive server (sbatch slurm/bano_nnint.sbatch serve --hours 1)
bash scripts/bano_all.sh --skip-seg      # reuse the nnInteractive masks in outputs/bano03/
```

It needs the prompts in `outputs/bano03/prompts/` (not in git). The SOFA run takes ~30–45 min on 4 cores; for that
part alone use `sbatch slurm/bano_sim.sbatch --mesh tied_coarse_smooth2 --steps full --name full_smooth2 --fp-iters 1`.
Viewer: `.venv/bin/python -m insufflation.bano_viewer --port 8082` (needs `scripts/bano_pack_viewer.py --runs ...` first;
refuses ports 8080/8081).

Evaluation fixes (2026-12-22): the skin of a tied mesh is the largest component of the outer boundary (small
crack remnants inside the body were counted as skin before); front lift is measured on dense face samples and
against the run's own start surface.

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

## Stage 3: meshes (`insufflation/meshing.py`, `scripts/bano_mesh.py`, conda env `mesh`)

- The region labels are cropped (30 mm below the caudal end of the abdominal block up to the top of the scan; legs
  cut off), resampled to an isotropic grid (4 mm coarse, 3 mm fine; nearest neighbour, the diaphragm is kept where
  its interpolated share is ≥ 0.3), and a wall of at least 2 voxels (26-connected) is enforced next to the outside.
- `pygalmesh.generate_from_array` meshes all labels at once (CGAL output goes to `outputs/bano03/logs/cgal_*.log`).
  Tet labels are taken from the label volume at the tet centroid (pygalmesh renumbers labels). Negative tets are
  fixed by swapping two vertices.
- **Variant "tied" (used now, fallback, not Bano):** one conforming mesh. The viscera are cut free from the wall
  by **duplicating the nodes** on the free part of the abdominal-viscera/wall interface (zero-thickness slit):
  free = interface faces anterior of the block's centroid in that axial slice, or within 10 mm of the diaphragm.
  The posterior part stays attached; rim nodes stay shared. The thoracic viscera stay attached to wall and
  diaphragm. A one-voxel slit in voxel space was tried first and failed on the coarse mesh: CGAL closed the thin
  gap in many places, so the slit broke into ~25 pockets.
- Variant "separate" (Bano, needs contact): code path exists (one-voxel gap around each viscera block), not used yet.
- Surfaces saved with the mesh: skin (without the cut faces at the crop planes), cut, pressure (= wall side of the
  slit), inner wall (wall side of slit + attached interface), abdominal viscera, thoracic viscera.
- Checks (`<name>.json`): node/tet counts, volume per region vs the resampled mask (2 % limit), degenerate tets,
  vertices shared between boundary components, element quality.
- **Geometry regularisation (levels `*_smooth*`, main mesh `coarse_smooth2`):** small skin appendages are removed by a
  morphological opening of the body mask (`skin_opening_vox`, removes teats and a ventral appendage), and every label
  is smoothed (Gaussian σ = `label_sigma_vox` voxels on each one-hot channel, argmax; the diaphragm is kept where its
  share is ≥ 0.45). Reason: on the raw labels, 1–2 tets inverted at 12 mmHg in every mesh (coarse, wall-refined,
  fine), always at teats, at the base of the appendage, or at creases of the inner wall surface. With the smoothing
  the wall-only run passes all checks. Own choice, not in Bano.
- CGAL is not fully deterministic between runs (a few tets differ): give a new level name instead of regenerating a
  mesh that a run uses.
- `--synthetic`: ellipsoid torso (wall 14 mm, diaphragm 8 mm) through the same code, as a regression test.

## Stage 4: simulation (`insufflation/sim/sofa_scene.py`, `scripts/bano_sim.py`, conda env `sofa`)

Units mm, g, s (stress in Pa). One MechanicalObject for the whole tied mesh; `TetrahedronFEMForceField`
(`method="large"`, co-rotational, one E and ν per tet: wall 24 kPa/0.49, abdominal viscera 15 kPa/0.45, thoracic
viscera 7 kPa/0.45, diaphragm 240 kPa/0.45), `DiagonalMass` (`Vec3,Vec3`, density 1e-3 g/mm³),
`EulerImplicitSolver` (Rayleigh damping, quasi-static), `SparseLDLSolver`, `FixedProjectiveConstraint`,
`SurfacePressureForceField` on the wall side of the slit (child node with a `TriangleSetTopologyContainer`, uses
the parent's MechanicalObject). Loads are ramped with a smooth step by a Python loop (`Ramp`).

- **Gravity direction:** from the CT table (stage 0: table centroid posterior of the body) → pig supine → +P.
- **Fixed strip:** skin nodes within `fixed_strip_mm` of the most table-side skin point, per 10 mm z-bin, whole
  length (Bano: posterior skin strip, table contact). The crop planes are free.
- **Pressure faces must be flipped** (`flip_pressure_faces: true`): with the faces as oriented from the wall tets the
  synthetic cavity collapsed (18.4 L → 2.8 L); flipped it grows.
- **Gravity (Bano):** inverse gravity (−g) on the CT shape → gravity-free rest shape; then normal gravity from that
  rest shape (ramped) and fixed-point refinement `rest ← rest − (x_g − x_CT)`; distance to the CT is reported per
  iteration. During the gravity steps the slit is **closed** (duplicated nodes merged back and fixed), because
  without contact the viscera would fall through the front wall under −g. Own choice.
- **Insufflation:** from the gravity state, gravity on, pressure ramped 0 → 12 mmHg, then held until at rest.
- **Linear solver:** `CGLinearSolver` with 200 iterations did not converge with ν = 0.49 (it damped the motion
  artificially: the inverse-gravity displacement was 4 mm vs 10 mm with LDL at the same time). `SparseLDLSolver` is
  used (about 2.5–4 s per step at 12k nodes on 2–4 cores).
- **Checks after every run** (`checks()`, also per step for NaN/inversion/displacement, the run stops at the first
  failure): NaN, inverted tets, displacement > 300 mm, wall volume change > 5 %, p99 node speed at the end
  > 5 mm/s (not at rest), viscera nodes behind the wall-side slit faces (penetration, flagged > 10 mm).
- `--wall-only`: only wall + diaphragm tets, pressure on the whole abdominal cavity surface (Bano's wall test).
- `--pressure-on-viscera` (**deviation from Bano**, who loads the wall only): the gas pressure also acts on the
  free viscera side of the slit. Faces of tets that share no face with the rest of the mesh (all 4 faces on the
  boundary: they hang on an edge or a node inside the slit, a defect of the node split) are left out, otherwise such
  a tet spins away.
- `--no-pressure-tangent`: `SurfacePressureForceField` without its tangent stiffness (gave the same result as with
  it in the main case; not needed).
- Sensitivity options: `--pressure-mmhg`, `--E-viscera`, `--nu-wall`, `--reuse-gravity <run>` (same mesh and
  materials only), `--dt`, `--settle`, `--fp-iters`.
- Fine meshes (~40k nodes): LDL is too slow, use `--solver cg --cg-iters 600` (checked against LDL on the coarse mesh:
  same end state in the wall-only test).
- Slurm: `sbatch slurm/bano_sim.sbatch --mesh tied_coarse_smooth2 --steps full --name full_smooth2 --fp-iters 1`.
- Outputs per run in `outputs/bano03/sim/<name>/`: `log.txt`, `checks.json`, `rest.npy` (gravity-free shape),
  `result.npz` (node positions per stage), `surfaces_start.npz` / `surfaces_final.npz` (for `bano_eval.py sim`).

## Stage 6: contact (Bano's separate bodies), history 2026-12-22 to 2026-12-28

The final state is in START HERE. The points below are kept in the order in which they happened; "now", "next" and "open" mean the date of the point.

Goal (main result): Bano as in the paper: separate bodies, frictionless contact (our assumption), 12 mmHg on the
inner wall surface only. Pressure on the viscera (variant A) is run once more with contact at the end, as a variant.

Plan and status (update after each step):

| Step | What | Pass criterion | State |
|---|---|---|---|
| C0 | case coordinates out of the public config (`docs/local/bano_case03.local.yaml`, merged by `load_config`) | | done |
| C1 | mesh with separate bodies (`bano_mesh.py --variant contact`): conforming CGAL mesh of the r2 regions; pieces of a body joined only by an edge/node relabelled (`contact_mesh.relabel_islands`); all abdominal-viscera interface nodes split except the area around the kidneys (`crack_contact`); spikes relabelled (`relabel_spikes`, see attempt 6); free viscera surface moved 1 mm inward (`inward_gap`), no node inside the wall | volumes within 2 % (the 1 mm gap costs ~3 % of the viscera volume), no inverted tets, no hanging tets | done: synthetic and real (`contact_coarse_smooth2`) |
| C2 | SOFA contact on the synthetic torso (`bano_sim.py --contact`): FreeMotionAnimationLoop, BlockGaussSeidelConstraintSolver, LocalMinDistance (alarm 3 mm, contact 0.5 mm), FrictionContactConstraint mu=0, triangle/line/point models on both sides, UncoupledConstraintCorrection with compliance 1/m per node | viscera < 1 mm inside the wall, nothing inverted, at rest | done (attempt 13, `synth_contact_p15`): LocalMinDistance without cone filter, triangle + point models, alarm 2 mm; pressure only, synthetic wall E x3 |
| C3 | real pig: same, gravity (inverse + forward) and 12 mmHg on the free inner wall | same checks | first day failed (final state: points 21 and 25): closed gravity steps -> impact at the switch (98019); gravity steps with contact -> pinching at the front-cranial corner in inverse gravity (98021) |
| C4 | evaluation, variant A with contact, viewer | | done (points 17 to 25) |

Kidneys for the attachment: nnInteractive, prompts `outputs/bano03/prompts/pre_kidneys.json` (one coronal box and one
point per kidney, placed on the CT by eye, not from manual labels). The left mask probably includes some tissue next
to the kidney; it only defines the attachment area, which is also limited to the back half of the
interface (posterior of the block centroid of each axial slice), within `contact.tie_margin_mm`.

C2 attempts on the synthetic torso (2026-12-22):
1. contact in all steps, `UncoupledConstraintCorrection` with its default compliance: ~8400 contacts were detected
   but had no effect (same motion as without contact; the default compliance is far too small in mm/g/s).
2. per-node compliance 1/m: contact acts, but inverse gravity (viscera pushed to the front wall) failed at step 12:
   viscera 3.9 mm inside the wall at the diaphragm corner, 1 inverted viscera tet; the Gauss-Seidel solver needed
   up to 664 iterations.
3. inverse gravity and gravity check with the cut closed (as in stage 4), contact from the insufflation step
   on (`contact.gravity_steps: closed`, a deviation: the gravity-free shape is computed with the viscera tied).
   Result (job 98005, `synth_contact_full3`): the gravity check on the closed synthetic mesh does not come to rest
   (speed grows from 6 to 60 mm/s at constant load after t = 1.2 s). This has nothing to do with contact (the
   closed mesh has no contact; face pairing checked: 1.0 mm apart, no tet flips when closed). The synthetic torso
   was never run with gravity before (stage 4 used it only for the pressure sign), and its pressure-only tied run
   also did not pass (`synth_pressure`: 2 inverted tets). Insufflation then started from a moving state: 13
   inverted viscera tets at step 1, 6.4 mm penetration.
4. pressure only with contact (`synth_contact_p2`): stopped at step 16, 1 inverted tet, 4 nodes 1-3 mm inside
   the wall. All failures (2-4) are at the two concave corners of the cavity on the back side (viscera against
   diaphragm, z ~ 455, and against the caudal end, z ~ 50), never at the tied rim. The inverted tets have all four
   nodes on the free viscera surface (flat surface tets, quality down to 0.03). Diagnosis: peak speed 157 mm/s x
   dt 0.02 s = 3.1 mm per step, more than the 3 mm alarm distance, so contacts are found late; the uncoupled
   correction then pushes single nodes back by mm, which flattens these tets.
5. synthetic test without gravity (gravity steps are not a contact problem, see 3), slower load (ramp 3 s,
   settle 2 s), alarm 6 mm (`synth_contact_p3`, local) and the same with dt 0.01 (job 98006, `synth_contact_p4`):
   both failed the same way (1 inverted tet, 2.3 mm). So the step size was not the cause.
6. Real cause, found with an exact point-in-tet test: **the mesh started with viscera nodes inside the wall**
   (synthetic: 11 nodes, up to 0.93 mm; real pig: 120 nodes). Where wall, diaphragm and thorax meet, single
   viscera tets poked into the corner; their faces point in opposite directions, the vertex normal is meaningless
   and the 1 mm gap move put the node into the wall. Such nodes start behind a wall triangle and are never
   picked up as contacts. Fix (`contact_mesh.relabel_spikes`, mesh rebuilt, old meshes kept as `*_v1`): tets
   with 3-4 faces on the other body, and viscera tets at folded surface nodes, take the label of the other side
   (synthetic: 33 tets, real: 361 tets; real diaphragm volume error -8.7 % -> -3.2 %, split skin nodes 57 -> 21);
   `inward_gap` also refuses moves that end inside a wall tet. Now no node starts inside the wall (both meshes).
   The run check now counts a node as inside only if it lies in a wall-side tet (the signed closest-point test
   gave false positives up to the gap width next to ridges).
7. `synth_contact_p5` (fixed mesh, default settings): got to load 0.65 (cavity 18.4 -> 30 L), then 1 inverted
   flat surface tet (quality 0.10) and one node 1.2 mm inside, again at the back corner between viscera and
   diaphragm. The uncoupled correction moves single nodes, which can flatten such tets for a step.
8. `synth_contact_p7` (transient inversions allowed): blew up during the ramp, cavity 18.4 -> 42.5 L, front lift
   135 mm, wall volume -6 %, 38 inverted tets, **all in the front wall** (none at the interface). The synthetic
   torso (18 L cavity, wide flat front) cannot carry 12 mmHg with Bano's wall E = 24 kPa; the tied synthetic run
   without contact also failed (`synth_pressure`). Not a contact problem.
9. For the synthetic test only, the wall E is raised x3 (72 kPa, `--E-wall`), so the deformation is in the range of
   the real pig. Own choice for the regression test; the real runs keep Bano's values.
   `synth_contact_p8` (default contact settings) and job 98014 `synth_contact_p9` (ramp 3 s, alarm 6 mm): both
   reach 12 mmHg, **at rest (p99 speed 0.07 mm/s), 0 inverted tets**, cavity 18.4 -> 23.7 L, lift 46 mm; but 17
   of ~2000 viscera nodes end 1-4.4 mm inside the wall (p99 0.07 mm), all at one corner (back right, viscera
   against diaphragm, z ~ 445-455). Identical in p8 and p9, so not a step-size or alarm question. The penetration
   appears at t = 0.8-1.2 s while the wall corner moves 4-6 mm towards the viscera, then stays constant. The
   triangles there are in the collision models.
10. `MinProximityIntersection` with surface normals (pushes back along the triangle normal): 20-30k contacts, 18-22 s
    per step, stopped (too slow for this session).
11. LocalMinDistance without its cone filter (`filterIntersection` is on by default and drops contacts whose
    direction is outside a cone built from the neighbouring normals, i.e. at sharp corners): with triangle, line
    and point models 27k contacts and > 1 min per step (`synth_contact_p12`, stopped); a larger contact distance
    of 1.5 mm (job 98017, filter on) was as slow (cancelled). With **triangle and point models only, alarm 2 mm,
    no filter** (`synth_contact_p14`): 4.8k contacts at the start, ~3 s per step; at rest (max speed 0.08 mm/s),
    0 inverted at the end (2 transient), **1 node** > 1 mm inside (4.35 mm; was 17 with the filter). That node sits
    on another fold of the viscera surface (2 viscera tets, face normals up to 111 deg apart after the gap move).
12. Fold rule widened (normals > 90 deg apart, at most 3 viscera tets at the node): synthetic 89 tets relabelled,
    real pig 461 (meshes rebuilt; previous ones kept as `*_v2`). Real mesh: viscera volume -3.2 %, 20 split skin
    nodes, 0 hanging tets, no node inside the wall.
13. **`synth_contact_p15` = p14 settings on the new mesh: PASSED** (12 mmHg, pressure only, synthetic wall E x3):
    max 0.96 mm inside the wall (0 nodes > 1 mm), 0 inverted tets (also none transient), at rest (max speed
    0.085 mm/s), cavity 18.4 -> 23.7 L, front lift 46 mm. These settings are now the config defaults
    (`contact.lmd_filter: false`, models triangle + point, alarm 2 mm, `transient_inverted: 20`).
    Limits of this test: no gravity (see 3) and a stiffer synthetic wall (see 8-9); 0.96 mm is close to the limit.

C3 on the real pig (2026-12-22):
1. Job 98019 (`full_contact`, gravity steps with the cut closed): the gravity steps are fine (fixed point: distance
   of the gravity state to the CT shape mean 0.60 / p95 1.55 / max 2.16 mm, at rest), but insufflation fails at
   once: 17 inverted tets at step 1, 789 at step 2 (637 in the diaphragm). Variant A (`full_contact_pvisc`, same
   gravity state) fails the same way. The start state is clean (0 inverted, 0 viscera nodes inside the wall, gap
   1 mm). Pressure only with contact from the CT shape works on the real mesh (`real_contact_p_test`, to load
   0.35, 1 transient inversion), so the real geometry is not the problem.
   Cause: the switch from the closed gravity state to the split mesh. Without contact the viscera accelerate
   exactly at g after the switch (`real_split_nocontact_test`: 196 mm/s after one step): in the closed gravity
   state they rest on the wall through the ties; split, they hang 1 mm from it and hit the wall within one step.
   The Gauss-Seidel solver then has to stop the whole viscera weight at once (1000 iterations, not converged)
   and the thin, stiff diaphragm breaks. Less contact compliance on the wall side (`--compliance-wall-scale 0.05`)
   only reduces it (195 inverted at step 2). The synthetic full run (attempt 3) failed the same way.
   So the deviation "gravity steps with the cut closed" does not work with contact.
2. Job 98021 (`full_contact_g`, gravity steps with contact, as Bano): inverse gravity failed at step 15 (load
   0.22, speed 149 mm/s): 29 inverted tets (21 viscera, 5 wall, 3 diaphragm), all at the front-cranial corner
   (position in the private log): the viscera are pushed against the front wall (gravity reversed)
   and get pinched where it meets the diaphragm. Same pattern as C2 attempt 2 on the synthetic torso.
   State at `outputs/bano03/sim/full_contact_g/fail_state.npz`.

C3 on the real pig, second day (2026-12-23). Hypothesis to test: the uncoupled (mass-only) contact correction is the
main cause of the failures. One change at a time:
1. **Exact correction, time per step.** `LinearSolverConstraintCorrection` with `SparseLDLSolver`
   (`parallelInverseProduct`, 12 threads). The cost is the dense contact matrix (contacts^2 x nodes), so the
   collision surfaces are decimated (`insufflation/collision_surface.py`): the interface is decimated once (half-edge
   collapses, kept nodes are FEM nodes) and the same coarse triangles are used on the wall side and the viscera side,
   so the two coarse surfaces do not start inside each other. Models: triangles on the wall, points on the viscera
   (one-sided; the checks now also count wall nodes inside the viscera, as information).

   | collision nodes per side | contacts at the start | time per step | mean / p95 distance FEM nodes to coarse surface |
   |---|---|---|---|
   | 2012 (all FEM nodes) | - | > 100 s (2 threads, first step not finished) | 0 |
   | 1071 (`--contact-nodes 1000`) | 1600 | 40 s (2 threads), 16 s (12 threads) | 0.36 / 1.7 mm |
   | 828 (`600`, dist 6 mm, normal 75 deg) | 1270 | 7 s (12 threads, other node) | 0.54 / 2.2 mm |

   The time drops quickly once the viscera leave the front wall (below 1 s per step at 270 contacts).
2. **Pressure only, no gravity, on `contact_coarse_smooth2`: failed the same way with every correction** (step 44, load
   0.96): uncoupled on the FEM surfaces 23 inverted tets, uncoupled on the coarse surfaces 23, exact 21. 21 of them are
   in the *wall*. Control without any contact (`--wall-only`, same mesh): also breaks (211 inverted).
   **Cause: holes in the wall.** The contact variant of `bano_mesh.py` skipped `make_slits`, which enforces a wall of
   at least 2 voxels in the tied variant. 20 inner-wall nodes lay on the skin, along the thin lateral front wall.
   So for the pressure load the hypothesis is **wrong**: the mesh was the cause. The exact correction does help the
   contact itself: no inverted viscera tets (uncoupled: 2), 7 instead of 41 viscera nodes inside the wall.
   Note: the earlier statement "the real geometry is not the problem" (point 1 of the first day) was based on a run
   that stopped at load 0.35 and is wrong.
3. **Mesh fix:** level `coarse_smooth3` = `coarse_smooth2` + `enforce_wall` (2 voxels, as in the tied variant) + viscera
   tets that touch the skin become wall (`relabel_skin_contact`, 5 tets). New check `inner_wall_nodes_on_skin` (now 0).
   No material value changed.

4. **Pressure only, no gravity, on `contact_coarse_smooth3`: improved, still FAILED** (not a valid intermediate result):

   | run | load reached | inverted at the end | viscera inside the wall |
   |---|---|---|---|
   | wall only, no contact (`s3_wallonly`, stops at the first inversion) | 1.0, stopped at t 1.3 s | 1 wall | - |
   | uncoupled (`s3_p_unc_c1000`) | 1.0, stopped at step 103 | 17 wall, 4 viscera | max 2.4 mm, 13 nodes > 1 mm |
   | exact (`s3_p_exact_c1000`, job 98031) | 1.0, full duration | 18 wall, 0 viscera | max 1.5 mm, 2 nodes > 1 mm |

   All 18 tets of the exact run are in one spot of the lateral front wall that balloons after full load is reached.
   The modelled wall is thin there. On the pre CT the viscera block reaches into the abdominal wall at this spot
   (image `thin_wall_spot_pre.png`, numbers in the local findings), so this is a segmentation error of the pre
   regions. The regions were not changed (decision open).
   The penetration comes from the 0.5 mm contact distance on decimated surfaces; next test: 1.0 mm (= initial gap).

5. **Contact distance 1.0 mm** (`s3_p_exact_c1000_d1`, job 98033, pressure only): same 18 wall tets, max 1.4 mm, 1 node
   > 1 mm. The nodes inside the wall are all on the coarse viscera surface, so the likely cause is the coarse
   *wall* surface, which lies up to 3.5 mm away from the FEM wall surface.
6. **Gravity steps with contact, exact correction** (`s3_g_exact`, job 98032): new mesh, 828 collision nodes, ramp 3 s,
   Rayleigh mass 10 (before: 2), contact distance 1.0 mm = initial gap, so the gap is closed from the start and there is
   no switch. **Inverse gravity reaches full load with 0 inverted tets** (98021: 29 at load 0.22). Criteria NOT met: max
   5.7 mm inside the wall, 59 nodes > 1 mm. The gravity check starts from the CT shape (`--gravity-start ct`).
   Several things changed at once, so this does not show which one helped. Control with the uncoupled correction and
   the same settings: `s3_g_unc`. Next: the same run with a collision surface at most 1 mm away from the FEM surface
   (`--collision-dist 1.0`, about 1700 nodes): `s3_g_exact_fine`.

7. **Hypothesis test for gravity** (`s3_g_unc`: same mesh, surfaces, ramp, damping and gap as `s3_g_exact`, only the
   correction is uncoupled): inverse gravity fails at step 30 (load 0.10) with 25 inverted tets and 7.5 mm penetration;
   the exact correction reaches full load with 0 inverted. So for the **gravity steps the hypothesis is confirmed**, for
   pressure only it is not (points 2 and 4: mesh and segmentation).
   Gravity checks of `s3_g_exact` (start from the CT shape, 0 inverted, p99 speed 0.4 / 1.7 mm/s): distance of the
   gravity state to the CT mean 3.59 -> 1.40 mm, max 21.5 -> 7.9 mm (tied: 0.60 / 2.16 mm), so the fixed point works with
   contact too. Penetration criterion NOT met: 31 -> 8 nodes > 1 mm, but max 3.3 -> 7.2 mm (coarse collision surface).
8. Decision (Adrian): the pre regions stay as they are for now; decide on the thin wall spot after the full run
   (`s3_full_exact_fine`, see point 9).
9. **Finer collision surface** (`s3_g_exact_fine`, job 98034, 1685 nodes, at most 1.0 mm off the FEM surface): inverse
   gravity at full load, 0 inverted, max 2.9 mm, 2 nodes > 1 mm (coarse surface: 5.7 mm, 59 nodes). Gravity check it0:
   0 inverted, distance to the CT mean 3.62 / max 19.3 mm, 4 nodes > 1 mm, max 2.6 mm (coarse: 31 nodes, 3.3 mm). Better,
   but the 1 mm criterion is NOT met. Check it1 was about to hit the 4 h limit (2400 contacts, 40 s per step, 5 s
   simulated), and the result is only written at the end. Fix: new option `--resume-gravity <run>` continues from the
   saved states. Job 98034 was cancelled at t = 1.3 s of it1; job 98044 (`s3_full_exact_fine`, 8 h limit) repeats it1 with
   2 s hold time (the coarse run is static after about 1.5 s) and goes on to 12 mmHg on the inner wall. Verified: the
   resumed run gives the same values as 98034 at t = 0.1 and 0.2 s.
10. **Gravity steps with contact: criteria met** (check it1 of `s3_full_exact_fine`, job 98044). 0 inverted tets, 0 viscera
   nodes inside the wall and 0 wall nodes inside the viscera. Confirmed by a separate point-in-tet test on all 2 x 1959
   interface nodes; the smallest node-to-wall gap is 0.38 mm, the median 1.02 mm (contact distance 1.0 mm). Distance to
   the CT mean 1.61, p95 3.87, max 5.97 mm (tied: mean 0.60, max 2.16 mm). At rest by our limit (p99 speed 1.2 mm/s), with
   two caveats: the max displacement still creeps by about 0.1 mm in the last 0.3 s, and the maximum speed over all nodes
   stays at about 19 mm/s, so a few nodes jitter. With the coarse surface, it1 still had 8 nodes > 1 mm (max 7.2 mm), so
   the collision surface must stay close to the FEM surface.
11. **First full run with contact: 12 mmHg reached, but criteria NOT met** (`s3_full_exact_fine`, job 98044). Two
   separate failures:
   - 15 inverted tets, all in the wall and all at the thin wall spot of the segmentation (as in points 4 and 5).
   - 18 viscera nodes > 1 mm inside the wall, max 7.9 mm, all in the cranial region at the diaphragm and its corner with
     the front wall, about 100 mm away from the thin spot. They enter during the ramp (first node > 1 mm at t = 1.4 s).
   Not fully at rest either: p99 speed 2.9 mm/s, max 12.9 mm motion of single nodes in the last 0.5 s (median 0.15 mm).
   Evaluation against the post CT, **only for orientation, the run failed its checks** (`bano_table_contact.py`):
   surface distances, gas volume and front lift are in the local findings.
   Why nodes pass through the wall: 13 of the 18 are collision nodes, so a missing node is not the main reason. Of the
   23 collision nodes that ever entered, 13 had no wall triangle to project onto in the frame before (12 % for the other
   nodes near the wall), 10 had one. The entered nodes do not sit where the wall bulges towards the viscera. So the
   one-sided contact (point on triangle, no edges) is a likely part of the cause, but not proven. Two tests, one change
   each, from the same gravity state: contact on both sides (`s3_full_twosided`), time step 0.01 s (`s3_full_dt01`).
12. **Half time step** (`s3_full_dt01`, job 98048, dt 0.01 instead of 0.02 s): criteria NOT met, but the penetration drops
   from 18 to 4 nodes > 1 mm and from 7.9 to 2.1 mm. So the time step is a large part of the cause. Still 19 inverted tets
   (17 in the wall at the thin spot, 2 in the viscera) and not at rest (p99 speed 7.1 mm/s).
   **Contact on both sides** (`s3_full_twosided`, job 98047, dt 0.02 s, about 1 h 20 min instead of 18 min for the 12 mmHg
   step): criteria NOT met. Aborted at t = 3.78 of 4 s because more than 20 tets were inverted (21: 17 wall, 4 viscera).
   Penetration is the best of the three runs in number: 1 node > 1 mm, max 2.4 mm (one-sided: 18 nodes, 7.9 mm). No wall
   node is more than 1 mm inside the viscera. So both the one-sided contact and the time step contribute. Not tested: both
   changes together. Neither changes the thin wall spot. Both runs invert a few viscera tets that the first run did not.
13. **Correction of the thin wall spot (approved by Adrian, images NOT approved yet, nothing recomputed).** nnInteractive
   on the pre CT only, started from the old mask (`"init"` in the prompt file, new in `bano_nnint.py`) plus 9 negative
   points in the front-left wall muscle. `scripts/bano_wallfix.py` takes only the wrong patch out of the old mask, adds
   nothing and writes new files; the masks in use are unchanged. No post CT and no manual labels were used.
   Finding: the spot is the middle of one connected leak (wall counted as viscera, with a straight cut edge that looks like a tile border of the
   automatic segmentation). Two versions: `wallfix_narrow` (only the spot) and `wallfix_wide` (the whole leak). Both give a wall of normal thickness at the
   spot; the narrow version leaves steps at its border and a thin wall directly cranial of it.
   Control: an independent nnInteractive mask with new boxes (`wallcheck_d`, never used in the model) gives nearly the
   same inner wall. It shows the same type of mistake at other places (listed in the local findings, NOT changed). One of
   them lies exactly where the worst nodes went through the wall in point 11.
14. **Inner wall correction of both masks (both approved by Adrian, 2026-12-23).** Adrian approved the complete version
   of point 13 and asked for all listed places plus the post CT, which is our ground truth. Rule: the boundary follows the
   inner side of the abdominal wall as visible in the same CT. `scripts/bano_innerwall.py`: majority of three nnInteractive
   masks (old, old corrected with points in the wall, independent with new boxes); at the psoas the corrected mask decides
   alone; kidneys and bladder are own objects and are kept. Each CT is judged alone, without manual labels or simulation.
   The post mask had the same mistake (left flank up to the skin, back muscles, pelvic muscles) and cut off parts of the
   kidneys. `bano_regions.py build` and `build_post` got `--seg` and `--suffix`, so the old files stay as they are. All
   results before this point use the old masks and must not be compared with later ones.
15. **Rerun with the corrected pre masks (job chain, runs without a session).** `slurm/bano_step.sbatch` runs one step and then
   its gate (`scripts/bano_gate.py`); a failed gate fails the job, so `afterok` stops the chain. Before, `bano_sim.py` ended
   with exit code 0 also after a failed run. Steps:
   - mesh: `mesh _innerwall _iw contact:coarse_smooth3 tied:coarse_smooth2` (new names, old meshes are kept);
   - `iw_gravity`: as `s3_g_exact_fine` (one-sided contact, dt 0.02 s: these settings met all criteria in point 10);
   - `iw_contact`: 12 mmHg on the inner wall, contact on both sides AND dt 0.01 s, ramp 2 s, hold 2 to 10 s;
   - `iw_tied`: the tied comparison run with the flags of `full_smooth2`.
   New rest criterion for the hold (`--stop-motion 0.1`): stop when 99 % of the nodes moved less than 0.1 mm in the last
   0.5 s. The old one (every node slower than 0.2 mm/s) is never reached in contact because single nodes jitter.
   Stiffness values, 12 mmHg and the pressure area are unchanged. Attachment checked on the new mesh: 2 patches at the kidneys, all kidney voxels inside the viscera region, psoas outside.
   Evaluation: point 17.

16. **Bowel loops in the post mask, and the volume check (post mask approved by Adrian, 2026-12-23).** Thin-walled, gas-filled bowel
   loops that float in the CO2 now belong to the viscera (nnInteractive, post CT only; `bano_regions.py build_post --loops`).
   The evaluation gas volume (cavity minus viscera) gets a little smaller by this; the CO2 measured by density stays the same, it never contained the big loop.
   A few small loops in the caudal part are still outside or cut. `scripts/bano_volume_check.py` compares both masks: the viscera are smaller in the post CT, also
   without bowel gas (numbers: local handover).
   Both masks have the same pelvic limit, reach the diaphragm dome, and contain both kidneys and the bladder.
   **Limitation:** this difference remains and is not forced to match. Most of it lies in the cranial half (liver,
   stomach), where the visible organ cross-section is smaller in the post CT and both masks follow the organ edge. The
   caudal part has slightly more in the post CT. The cause is not proven. Hypotheses [A]: less blood in liver and spleen
   under pressure, tissue moved past the pelvic limit, remaining segmentation error.

17. **Masks frozen, evaluation as a job chain (2026-12-23).** Final masks of case 03: `outputs/bano03/final_masks/` (read-only:
   pre labels, post masks, kidneys, registration). The SHA-256 checksums are in git, `configs/bano03_final_masks.sha256`.
   `bano_eval.py --final` checks them on every call, stops if a file changed, and writes to `eval_final/`. **The masks must
   not be changed after seeing results.** The results on the old masks stay in `eval/`; the two sets must not be mixed.
   Rules fixed before the results were known: a run passes if it finished, has 0 inverted tets, is at rest (99 % of the nodes
   moved < 0.1 mm in the last 0.5 s) and, with contact, has no viscera node > 1 mm inside the wall. A failed run stays in the
   table, marked FAILED, with how far it got and why (`scripts/bano_report.py`, tested on old failed runs).

   | Job | What | Starts |
   |---|---|---|
   | 98065 | gravity with contact, `iw_gravity` | running |
   | 98066 | 12 mmHg with contact, `iw_contact` | only if 98065 passes |
   | 98067 | bonded run, `iw_tied` | done; just missed the rest rule (p99 motion 0.12 mm, limit 0.1) |
   | 98073 | frozen surfaces + "do nothing" | done |
   | 98074 | evaluation of `iw_tied` + table | done |
   | 98077 / 98078 | `iw_tied_rest`: same gravity state and settings, pressure held longer; evaluation | done, at rest after 3.0 s (p99 motion 0.03 mm), 0 inverted; same metrics as `iw_tied`. **This is the bonded run in the table** |
   | 98075 | check of the gravity step; if it failed: short diagnosis, cancels 98066, starts nothing new | when 98065 ends |
   | 98076 | evaluation of `iw_contact` + table | when 98066 ends (also if failed or cancelled) |

18. **First contact run on the frozen masks: 12 mmHg, 0 inverted, at rest, but FAILED** (`iw_contact`, 98066): 5 of 1755
   viscera nodes more than 1 mm inside the wall, max 5.7 mm, all at the diaphragm. The gravity step passed (`iw_gravity`).
   **Cause (checked frame by frame):** 4 nodes slide correctly at 1.00 mm distance until they are over an edge where two
   triangles of the wall surface form a ridge (10, 19, 28, 46 deg). Triangle-Point contact needs the point to project into a
   triangle and Point-Point only covers the corners, so over a ridge edge nothing is found: the node falls through within
   0.05 s. `LocalMinDistance` has no sign, so afterwards contact pushes it further in from the wrong side. The fifth node was
   already caught this way in the gravity step (1.00 mm behind the surface = the contact distance, just inside the limit).
19. **Fix: edge contacts on the ridges** (2026-12-24, decided without Adrian, who was away and asked for that).
   `--contact-ridge-deg 3`: `LineCollisionModel` on the wall edges that stick out by more than 3 deg in the CT or start shape
   (`ridge_edges`), against the viscera points. Not on all edges: the cause is only at ridges, and cost grows with the square
   of the number of contacts. `--repair-start`: nodes on the wrong side at the start go back to the contact distance (1 node,
   2.0 mm), because contact would hold them there; chosen instead of repeating the gravity step. Mesh, gravity state, pressure,
   stiffness, masks and the 1 mm rule are unchanged.
   **Short test:** `--replay-from iw_contact --replay-t 1.4` restarts from the saved frame before the nodes fall.
   98144 `test_edge_old` = old settings (must reproduce the fall), 98145 `test_edge_new` = with the fix.
   Result: the old settings lose the same 4 nodes again (max 5.7 mm, FAILED); with the fix no viscera node is on the wrong side in
   any checked frame (every 0.2 s), 0 inverted, PASSED. So no second fix was needed. Seen in both tests, not a criterion: 2 wall
   nodes up to 5 mm inside the viscera; probably the same effect the other way round (ridges of the viscera), not checked.

   | Job | What | Starts |
   |---|---|---|
   | 98146 | `iw_contact_edge`: Bano with contact, 12 mmHg on the wall only | if 98145 passes |
   | 98147 | `iw_contact_edge_A`: variant A, 12 mmHg also on the free viscera surface (deviation from Bano) | if 98145 passes, parallel |
   | 98148 / 98149 | evaluation of each run, also if failed | after 98146 / 98147 |
   | 98150 | final `report.md` | after both evaluations |

   New in the report: how far the top of the viscera sinks (`bano_eval.py sink`), compared with the real CT. Both runs use the
   settings of `iw_contact` plus the two options above.

   **Result (2026-12-24, 18:40): the fix removes the old error, but two viscera tets now collapse.** Both runs finished (4.6 h and
   4.2 h, 12 CPUs). No viscera node is on the wrong side of the wall any more. The same two neighbouring tets (near the
   diaphragm) flip back and forth until the end in both runs, not in the run before the fix. They hang on one surface node
   that belongs to no other tet: its neighbours stay at the wall, it moves inwards, and the surface folds flat there.
   - 98146 Bano: passes the rule only because its last step has no inverted tet (30 of the last 100 steps have 2). Marked "passed
     at the last step only, not stable". Not a clean pass.
   - 98147 variant A: FAILED, 2 inverted tets at the last step.
   - Not caused by the pressure on the viscera (Bano has none there). Assumption, not tested: with the fix the viscera are squeezed
     together more at the diaphragm, and this node is the weakest spot of the mesh. The short test ended at t = 2.8 s, before the
     collapse in the Bano run (3.07 s).

   **Decisions:** the rule was not changed after seeing the results; `bano_report.py` now also reports inverted tets in the last 0.5 s.
   No run was repeated (no technical crash) and no second fix was tried (only allowed after a failed short test). The table step of
   98149 crashed when conda was started; the table was written again with the same script.

20. **Last fix: weak spots of the mesh** (2026-12-24 evening, Adrian agreed to the mesh change). Defect: tets that hang on one
   surface node. The old contact mesh had 44 surface nodes with only 1 or 2 tets (28 wall, 16 viscera), the old bonded mesh 242.
   One rule for the whole mesh (`move_weak_tets`, mesh level `coarse_smooth4`, key `min_tets_per_surface_node: 3`): the tets of such a
   node go to the other side of the surface (neighbour region, or out of the mesh on the skin), repeated until none is left.
   60 nodes, 116 of 42845 tets; `bano_gate.py mesh` checks it. Masks, pressure, stiffness, contact and the 1 mm rule are unchanged.
   Both variants (`contact_coarse_smooth4_iw`, `tied_coarse_smooth4_iw`) now have the same tets and regions, only the cut differs.

   **Stricter rule (Adrian, before the runs):** no inverted tets in any step of the final hold (every step at full pressure).
   In `bano_gate.py` and `bano_report.py`, applied to the old runs too: `iw_contact_edge` is FAILED under it.

   **Short test:** `--replay-from` now also works across meshes (`transfer_displacement`). Starts at t = 1.4 s from the old run with the
   same load, runs to t = 4.0 s, so past the old flips (3.07 s Bano, 2.14 s variant A).

   | Job | What | Starts |
   |---|---|---|
   | 98174 | gravity with contact, `nw_gravity` | FAILED the 1 mm rule |
   | 98175 | bonded run with its own gravity, `nw_tied` | passed |
   | 98176 / 98177 | short tests `test_nw_bano` / `test_nw_A` | not run (98174 failed) |
   | 98178 | `nw_contact`: Bano with contact | not run |
   | 98179 | `nw_contact_A`: variant A (deviation from Bano) | not run |
   | 98180 | diagnosis of the gravity step | after 98174 |
   | 98181, 98183, 98184 | evaluation of `nw_tied`, `nw_contact`, `nw_contact_A`, also if failed | after each run |
   | 98182 / 98185 | `report.md` after the short tests / final | after the tests / after all evaluations |

   The full runs do not depend on the result of the short tests: this is the last fix, and without them there would be no rows to
   compare. Expected time (from the old runs): gravity 2 h, tests 0.5 h, full runs about 5 h.

   **Result (2026-12-25 00:20): the chain stopped at the gravity step.** Numbers: `docs/local/phase-1-track-a-findings.md`.
   - 98175 `nw_tied`: passed, no inverted tets in the final hold. Almost the same distances as on the old mesh.
   - 98174 `nw_gravity`: FAILED the 1 mm rule, 2 viscera nodes on the wrong side of the wall. 98176-98179 were never started.
   - So the mesh rule is **not tested with contact**. There is no valid contact run on the new mesh.
   - Probable cause (not tested with a run): `--contact-ridge-deg` acts only on the insufflation step; the gravity steps have no edge
     contacts, so nodes can still fall through at a ridge there. One node was still on the correct side after the first gravity check. The
     other was already on the wrong side in the old `iw_gravity`, which passed only because its depth was just below the limit.
     Both are far from the changed tets.
   - Not repeated: no technical crash, and edge contacts in the gravity step would be a new fix. Open decision for Adrian.

21. **Same contact settings in every step** (2026-12-25, approved by Adrian as the completion of point 19; last run for case 03).
   Checked in the code: the gravity steps differed from the insufflation step in more than the edge contacts:

   | Setting | Gravity steps before | Now in ALL steps |
   |---|---|---|
   | Collision models, wall / viscera | Triangle / Point (one-sided) | Triangle,Point / Triangle,Point (both sides) |
   | Edge contacts on wall ridges | none | above 3 deg in the CT or start shape |
   | Start repair (viscera nodes on the wrong side) | none | on |
   | Time step (large part of the cause in point 12) | 0.02 s | 0.01 s |
   | Collision surfaces | `--contact-nodes 1000 --collision-dist 1.0` | same |
   | Contact distance / alarm distance | 1.0 / 2.0 mm | same |
   | Friction | 0 | same |
   | Search | LocalMinDistance, cone filter off | same |
   | Contact correction | exact (`linear`) | same |
   | Contact solver | block Gauss-Seidel, at most 1000 iterations, tolerance 1e-6 | same |
   | Damping | Rayleigh mass 10, stiffness 0.05 | same |

   All steps means: inverse gravity, both gravity checks, both short tests, Bano, variant A. The bonded run has no contact.
   In the code, `prepare_contact` in `bano_sim.py` is now the only place that sets up the contact of a step. It writes the settings
   of every step to `checks.json` (`contact_settings`) and stops the run if a step differs from the others or from the gravity run
   it starts from. A gravity run without recorded settings (older runs) is refused.
   Masks, mesh, pressure and stiffness are unchanged.

   **Not a contact setting, but changed (decision):** the gravity checks now end by the same rest rule as the insufflation: at least 2 s at
   full load, then stop when 99 % of the nodes moved less than 0.1 mm in 0.5 s (`--gravity-stop-motion 0.1`), instead of always 5 s.
   Reason: with the slit almost closed there are three times as many contacts, and a step took about 290 s instead of 20 s in the old runs.

   <!-- gt -->**Short gravity tests** (gravity checks of `nw_gravity` repeated from the CT shape, every step saved; old = control):

   | Test | Settings | Result |
   |---|---|---|
   | `gt_old0` (98187) | old | node 10516 slips through at t = 0.02 s and stays inside |
   | `gt_new0` (98189) | new | passed to t = 0.60 s: node 10516 stays on the free side, no node > 1 mm inside, no inverted tets |
   | `gt_old1` (98188) | old | node 10516 slips through at t = 0.02 s, node 10341 at t = 0.20 s |
   | `gt_new1` (98190) | new | passed to t = 0.20 s: no node inside the wall, no inverted tets, both nodes on the free side |
   | `gt_new1b` (98203) | new | passed, continues `gt_new1` from t = 0.20 s (velocity 0) to 0.45 s: no node inside the wall, no inverted tets, both nodes on the free side (gate script crashed on the node, repeated by hand) |

   `gt_new1` was submitted before the control showed that node 10341 slips only at 0.20 s, so alone it does not cover that place.
   `gt_new1b` does, but it runs in parallel to the first hours of the gravity step 98191 and not before it, because submitted jobs were not to be
   touched. If it fails, the gate of the gravity step decides, as planned. The gate script of 98188 crashed (segmentation fault); it was repeated by hand.

   **Rescue job** 98202 (`slurm/bano_rescue.sbatch`, new file): starts only if 98191 does not end cleanly. If only a program crashed (seen twice), it repeats the gate and submits the rest of the chain again, once. If gravity really failed its rule, it starts nothing.<!-- /gt -->

   **Rule for a slightly missed gravity step (Adrian, before the run):** if only the 1 mm rule is missed, by at most 5 viscera nodes, none
   deeper than 3 mm, and no tet is inverted, Bano and variant A still run, but are labelled "FAILED: gravity step"
   (`gravity_verdict` in `bano_gate.py`). Anything worse stops the chain. The 1 mm rule itself is unchanged.

   **Jobs** (2026-12-25, 12 CPUs each; expected about 1 to 2 days in total, no session needed):

   | Job | What | Starts |
   |---|---|---|
   | 98187 / 98188 | short gravity tests with the OLD settings (control), `gt_old0` / `gt_old1` | at once |
   | 98189 / 98190 | short gravity tests with the new settings, `gt_new0` / `gt_new1` | at once |
   | 98191 | gravity, `sc_gravity` | if 98189 and 98190 pass |
   | 98192 / 98193 | short tests `test_sc_bano` / `test_sc_A` (t = 1.4 to 4.0 s, past the old flips) | if 98191 passes or misses only slightly |
   | 98194 / 98195 | `sc_contact` (Bano) / `sc_contact_A` (variant A), parallel | same, after both short tests (also if these fail) |
   | 98196 | diagnosis of the gravity step | after 98191 |
   | 98197 | report after the short tests | after 98192 and 98193 |
   | 98198 / 98199 | evaluation of the two runs, also if failed | after 98194 / 98195 |
   | 98200 | final report + result block below | after everything |

   **Gravity step `sc_gravity` (98191): passed** (2026-12-25, 16:50, 13.6 h). No viscera node inside the wall, no inverted tets, at rest.
   The rule counts viscera nodes inside the wall. In the other direction, one wall node lies 2.2 mm inside the viscera; this is reported, but no pass rule.
   Limitation: a run can pass although single wall nodes lie more than 1 mm inside the viscera. `report.md` lists this for Bano and variant A
   (text in `notes.md`; the numbers of the full runs are written by the last job under "State of the runs").
   Short tests `test_sc_bano` / `test_sc_A` (98192 / 98193): both **passed** (17:20), 0 inverted tets in all 201 steps at full pressure, past the old flips.
   They start from the shape of an old run at t = 1.4 s. The main runs 98194 / 98195 started at 17:19.

   **Known small error in the report script** (found after submitting; not changed, because the waiting jobs use it): `in_queue` also finds a
   run that is only named as an input of another job. So the table step of 98197, 98198 or 98199 can stop with an IndexError while other
   jobs still wait or run. The distances are saved before that step, and 98200 runs when no other job is left, so the final report is not affected.

   **Result:**
<!-- result sc: start -->
Written by the last job of the chain, 2026-12-26 12:16:

- Gravity step of the contact runs (`sc_gravity`): passed.
- Bano, viscera bonded to the wall (`nw_tied`): passed.
- Bano with contact (`sc_contact`): FAILED.
- Variant A with contact [deviation from Bano: 12 mmHg also on the viscera] (`sc_contact_A`): FAILED.
- Short test, load of Bano (`test_sc_bano`): passed.
- Short test, load of variant A (`test_sc_A`): passed.
<!-- result sc: end -->

   **Why both full contact runs failed (2026-12-26, read from the saved states, no new run).** In both runs the same single viscera node went through the wall during
   the pressure ramp and stayed there. All other criteria were met (no inverted tets, at rest, gravity step passed). One or two mesh edges away, a wall node was already inside
   the viscera at the end of the gravity step and was pulled further in during the ramp; the viscera node went through at about the time of this maximum. Probable
   link, not tested: the overlap of the wall node comes first. The short tests did not show it: they start at t = 1.4 s from the shape of an old run.
   Node numbers, depths and times: local findings.
   **Case 03 ends here:** no further run and no further fix.

22. **Debug viewer** (2026-12-25, `insufflation/debug_viewer.py`, new file; reads saved files only, starts no simulation, writes nothing).

   ```bash
   .venv/bin/python -m insufflation.debug_viewer          # port 8083, then open it in the Ports tab of VS Code
   .venv/bin/python -m insufflation.debug_viewer --list   # which data exists, what is missing (no server)
   ```

   Runs are grouped by Stand 1 / 2 / 3, plus a group with the gravity steps and short tests. Five views: Segmentation, Mesh, Simulation,
   Problems, Evaluation. New runs appear by themselves (checked every 30 s). Passed / failed uses the rules of the report. About 0.7 GB RAM.
   **Case 10 added** (2026-12-27): own entries "Case 10 (final masks)" and "Case 10: gravity step" in the first dropdown; "Compare with" and the full table can
   show both cases. Its runs have the same folder names as in case 03, so each case has its own `Store`.
   Tested with failed runs (`iw_contact`, `iw_contact_edge_A`, `full_contact`): counts of inverted tets and penetrating points and the
   mean errors are the same as in the report. Checked in a headless browser, not on a normal screen.

   **Data that is missing** (the viewer says so):
   - `full_contact` (first contact try, Stand 2): no time data, only start and last state.
   - `iw_gravity`, `nw_gravity`: no time data, only the final state. The new gravity steps save their states.
   - `full_smooth2`, `full_smooth2_pvisc2`: inverted tets not saved per step, so they are counted at the 26 saved states.
   - `s3_full_dt01`: never evaluated against the real CT.
   - Stand 2 has no own bonded run or variant A: both use the mesh of the first segmentation; only the real CT masks they are compared
     with are the corrected ones. The viewer shows this at the run.

23. **Diagnosis of the viscera error in case 03** (2026-12-26, saved results only, no new run, no mask changed).
   `scripts/bano_region_error.py` splits the viscera error by region (upper, middle, lower, sides), compares simulated with real sinking and
   shows where the post viscera mask is smaller. Output: `outputs/bano03/diagnosis/`; half-page summary with the numbers:
   `docs/local/case03-diagnosis.md` (both not in git).

24. **Case 10, segmentation** (2026-12-26). Masks approved and frozen on 2026-12-27, see point 25.
   - **Same parameters as case 03:** `configs/bano_case10.yaml`; `scripts/bano_same_params.py configs/bano_case10.yaml` checks that only the case
     and the paths differ. Coordinates read from the scans (pelvic limit, x of the spine) are in `docs/local/bano_case10.local.yaml`.
   - **Masks:** nnInteractive only; case 10 has no manual labels. The prompts of each CT are placed on that CT alone.
     Per CT: first mask, corrected mask (points in the wall), independent mask with new boxes; majority of the three (`bano_innerwall.py`).
     Kidneys and bladder are own objects and always kept; bowel loops are viscera; the pelvic limit is set on the pre CT and mapped into the post CT.
   - **Differences to case 03 that the scan forces:** the pig lies rolled around its long axis. The registration looked for the spine at the
     body midline; `eval.reg_mid_x_mm` now gives the x of the spine (same window width, case 03 unchanged). The back box of `bano_innerwall.py`
     holds coordinates of case 03; case 10 has no box unless `regions.back_box` is set.
   - **New check:** `scripts/bano_mask_check.py --config <cfg> --pre <labels> --post <post_eval>` gives wall thickness (smallest, percentiles, thin
     spots with CT index), viscera volume pre and post with and without gas, kidneys, and the overlays. Tested on the frozen masks of case 03.
   - **State 2026-12-26, 15:20:** masks finished (approved the next day). Overlays: `outputs/bano10/check/`.
     Rebuild from the nnInteractive masks: `bash outputs/bano10/logs/build_all.sh`.
   - **Learned:** (1) the wall thickness check found a large area where the pre wall was counted as viscera; two of the three masks had the same error,
     so the majority alone does not catch it. (2) Many points in one object can make nnInteractive grow over the body or switch to one organ: check
     the voxel count after each point (`*.done` file). (3) Rectum and gas-filled loop are extra own objects (`--keep`).
   - **Decided (Adrian, 2026-12-27):** this pre CT already contains free air in the abdomen. It stays counted as viscera, as the unchanged pipeline does; listed as a limitation.
   - **Resume:** GPU server `sbatch --output=outputs/bano10/logs/nnint-%A.out --error=outputs/bano10/logs/nnint-%A.err slurm/bano_nnint.sbatch serve
     --config configs/bano_case10.yaml`, requests with `bano_regions.py request --config configs/bano_case10.yaml --phase .. --region ..`. Then
     `bano_innerwall.py` (pre), `bano_regions.py build`, `bano_eval.py register`, `bano_innerwall.py` (post), `bano_regions.py build_post`, `bano_volume_check.py`,
     `bano_mask_check.py`. State and numbers: `docs/local/phase-1-track-a-findings.md`.

25. **Case 10, full chain with the final settings of case 03** (2026-12-27 to 2026-12-28).
   - **Out-of-memory kills of 2026-12-26: no damage.** Both killed processes were a display script that only writes pictures to a temporary folder. All 110 files
     of case 10 were read completely, and the CT cache is identical to the source volumes.
   - **Masks approved** (Adrian, pre and post, free air counted as viscera) **and frozen:** `outputs/bano10/final_masks/`, checksums in `configs/bano10_final_masks.sha256`,
     checked at every evaluation.
   - **Meshes** (98490, with the weak spot rule): both gates passed, no weak spot left.
   - **Gravity and table: passed** (`scripts/bano_table_check.py`; image `outputs/bano10/check/table_contact_contact_coarse_smooth4_iw.png`). Gravity points to the
     table, and the fixed strip lies where the pig touches it, beside the spine. Limits [A], set before the result: angle 5 deg, median gap 8 mm, 20 mm to the centre of the contact area.
     The first version of the check missed the gap limit in both cases: it used the table mask, which holds only pieces of the board under the pig. The board is now
     found in the CT itself; the limits are unchanged. First result kept as `*_first_table_mask.*`.
   - **Same settings as case 03:** `slurm/bano_case_chain.sh` holds the exact flags of `sc_gravity`, `nw_tied`, `sc_contact`, `sc_contact_A` (same run names in `outputs/bano10/sim/`);
     `scripts/bano_same_params.py` compares the configs. The simulation code is unchanged since the case 03 runs. The case is chosen with `BANO_CONFIG` and `BANO_OUT`.
     Not run: the short tests of case 03 (`test_sc_*`), they restart from an old run that case 10 does not have.
   - **Rules:** 1 mm rule unchanged. A slightly missed gravity step (at most 5 nodes, none deeper than 3 mm, no inverted tets) lets the runs start, labelled as failed. A failed step
     is only diagnosed: no fix, no repeat, no change because of case 10 results.
   - **Limitations of case 10:** free air in the pre CT counted as viscera; opening in the abdominal wall; pig lies rolled; viscera mask smaller in the post CT;
     wall nodes inside the viscera are reported but no pass rule.

   | Job | What | State |
   |---|---|---|
   | 98491 | gravity with contact, `sc_gravity` | **done, passed** (2026-12-28, 04:45, 14.7 h) |
   | 98492 | bonded run, `nw_tied` | **done, passed** (2026-12-27, 14:27) |
   | 98493 / 98494 | Bano with contact `sc_contact` / variant A `sc_contact_A` | **done, both FAILED** the 1 mm rule |
   | 98495 | "do nothing" | **done** |
   | 98496 | diagnosis of the gravity step | **done** |
   | 98497 / 98498 / 98499 | evaluation of bonded / Bano / variant A | **done** |
   | 98500 | final report, result block below, table next to case 03, short diagnosis of failed runs (`scripts/bano_compare.py`) | **done** (2026-12-28, 09:40) |

   **Result** (written by the last job; table with case 03 next to case 10 in `outputs/bano10/eval_final/compare.md` and in the local findings):
<!-- result case10: start -->
Written by the last job of the chain, 2026-12-28 09:40:

- Gravity step of the contact runs (`sc_gravity`): passed.
- Bano, viscera bonded to the wall (`nw_tied`): passed.
- Bano with contact (`sc_contact`): FAILED.
- Variant A with contact [deviation from Bano: 12 mmHg also on the viscera] (`sc_contact_A`): FAILED.
<!-- result case10: end -->

   **Why both contact runs failed** (2026-12-28, read from the saved states, no new run). In each run one single viscera node, a different one in each run, slipped through the
   wall during the pressure ramp. After that the contact holds it on the wrong side at exactly the contact distance (1.0 mm). This distance equals the limit of the rule, so
   the rule is missed only by rounding. The slip itself is real: the node should not be inside the wall at all. Everything else was met: gravity passed, no inverted tets,
   at rest, 12 mmHg reached. The rule stays unchanged and the runs count as failed; no fix, no new run.

26. **Preparation of the merge with track B** (2026-12-28, no merge, no new run, no frozen file touched).
   - **Same structure in both pigs:** all files that track B needs have the same folders, names, keys, types and axis order in `outputs/bano03` and `outputs/bano10`. Remaining differences,
     none of them needed for the hand-over:

     | Where | Difference |
     |---|---|
     | `eval_final/result_*.json` | case 03 also has `metric_incl_pelvis` and `z_range_incl_pelvis` (second range for older meshes); use `metric` in both |
     | `cache/work_*.npz` | case 03 also has the manual labels 22 to 30; case 10 has none |
     | `sim/nw_tied/` | case 10 also has the states of the gravity checks (`gravity_frames_it*`, `diag_gravity_check_it*`), written by a newer script version |
     | `eval_final/compare.md` | only in case 10 (both pigs side by side) |
     | names of the masks before freezing (`seg/`, `prompts/`), older runs, meshes and `eval/`, `viewer/`, `diagnosis/` | case 03 has more history; only `final_masks/` counts |
     | `final_masks/` | same files, all read-only; in case 03 the folder itself is read-only too |

   - **Track B:** after `git fetch` there is no `sim-phase1-track-b` on `origin` (branches: `main`, `simulation`, `Kick-off`, `Reconstruction`, `DA3`, this one). So no difference to `quick_eval.py`
     can be listed yet. Compare as soon as the branch exists: `git diff origin/sim-phase1-track-a origin/sim-phase1-track-b --stat`.
   - **What to compare with `quick_eval.py`:** registration (rigid, trimmed ICP, spine and pelvis, 30 mm window around the midline or `eval.reg_mid_x_mm`); direction of the distance (each simulated
     vertex to the closest point of the real surface, vertices + 1 sample per mm²; the reverse direction is stored too); evaluated z-range (abdominal block to top of the thoracic block, 20 mm
     away from the scan ends); mean over vertices, not weighted by area; masks smoothed (sigma 0.7 voxel) before marching cubes. Different choices here change the mm values.
   - **Possible conflicts:** against `simulation` this branch adds files and changes only `pyproject.toml` (+ `pyyaml`) and `uv.lock`; a track B branch from `simulation` conflicts there if it also adds
     packages (keep both lines, then `uv lock`). `docs/phase-0.md` section 8 planned `insufflation/registration.py` and `insufflation/evaluation.py` for track B: no such file here, so no clash.
     Tested without merging (`git merge-tree`): `Kick-off`, `Reconstruction` and `DA3` conflict with this branch in `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock` (separate history since `main`).
     Keep the data rules of our `.gitignore` in every resolution.
   - **Who uses `quick_eval.py`:** `bano_eval.py`, `bano_mask_check.py`, `bano_region_error.py`, `bano_pack_viewer.py`, `debug_viewer.py`. If track B's evaluation replaces it, keep these functions or change the five files.
   - Coordinates of case 03 that were still in `scripts/bano_innerwall.py` moved to the private config (same values).

Contact solver notes: `GenericConstraintSolver` no longer exists in SOFA 26.06 (use `BlockGaussSeidelConstraintSolver`).
`LinearSolverConstraintCorrection` with SparseLDL did not finish one step in 150 s (thousands of contacts: each needs
a solve); `UncoupledConstraintCorrection` runs at ~3 s per step. The penetration check is now exact (closest point
on the closed inner wall surface, free + tied faces).

Assumptions for stage 6 [A]: frictionless contact; the abdominal viscera are attached to the back wall around the
kidneys (kidneys from nnInteractive, attachment = interface within a margin of the kidneys), elsewhere free; the
thoracic viscera stay tied to the chest wall and are separated from the diaphragm only if time allows (first runs:
tied, a deviation from Bano). Stop rule: if contact is not stable after about a day of work, stop and report.

## Stage 5: evaluation, figures, viewer

- Two evaluation ranges: the main one starts at the caudal end of the current abdominal block (the pelvic limit);
  `eval.z_min_incl_pelvis_mm` gives a second range that includes the pelvic part still present in older meshes.
  Medians are the `q2` values.
- `scripts/bano_eval.py sim --surfaces outputs/bano03/sim/<run>/surfaces_final.npz --name <run>` → metrics json.
- `scripts/bano_figures.py --run <run>` → contours of the result on the registered post CT (PNG in `outputs/`).
- `scripts/bano_pack_viewer.py --runs <run> ...` → small files in `outputs/bano03/viewer/`, then the viewer
  (`insufflation/bano_viewer.py`, viser): tab 3D (pre → inflated slider, error colours, ground-truth surfaces),
  tab CT (pre / registered post with regions), tab Numbers (metric table with Bano's values).

These tools belong to the first, bonded runs of case 03. The final evaluation and the debug viewer are in START HERE, sections 3 and 4.
