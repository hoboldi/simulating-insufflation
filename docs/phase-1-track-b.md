# Phase 1 Track B — independent rigid CT registration

Step 4 of [the Pair A plan](context/pair-a-plan.md). The reference frame is **pre-insufflation CT, LPS millimetres**.
Only the original two CTs enter registration. No simulation geometry, tracking pose, handover files,
organ annotations or soft-tissue correspondence enters the fit. Post CT remains evaluation-only.
The output is a candidate for human review. Downstream evaluation is outside this step.

## Reproduce

Use the [Phase 0](phase-0.md) Python 3.11 uv environment and set ATLAS_ROOT in the environment or local
ignored .env. Set CASE to one dataset case ID in the shell. Run from the repository root.
Keep all cases, paths, logs, images and derived measurements on the cluster.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
umask 077
mkdir -p outputs/logs
sbatch slurm/register_ct.sbatch "$CASE"
# After successful registration and native intensity checks
sbatch --partition=students --export=ALL,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 slurm/viewer.sbatch "$CASE" 8094 --registration
```

The registration job uses 4 CPUs, 24 GiB, 45 minutes and no GPU. The Phase 0 viewer requests 4 CPUs,
24 GiB and 4 hours. Inspect outputs/logs/register-JOBID.out and .err and viewer-JOBID.out and .err.
Use the cluster SSH tunnel from the viewer log. Do not enable external sharing. The viewer may take
several minutes to initialize Phase 0 labels. By default the registration flag confines loading to the named case. To review multiple registered cases,
append `--cases "$OTHER_CASE"` to the viewer command and request 32 GiB with `sbatch --mem=32G`.
Use Viewer → Fall to switch. The tab, point clouds and sliders are rebuilt for the active CT grids.
The first run used separate Slurm jobs for the fit and secondary check. The batch script now runs both
in sequence. To repeat only the check in an adequate CPU allocation, run
`.venv/bin/python -m scripts.check_registration --case "$CASE"`.

## Method and assumptions

- Phase 0 Case loads [i,j,k] arrays and verifies LPS and axis alignment. The selector requires positive
  spacing. Reject oblique or reversed grids. Use native physical points p = origin + spacing * index.
  The two grids can have different origins and spacings. Resampling for display uses
  inv(post_affine) @ inv(T_post_to_pre) @ pre_affine. Only the 3D display converts mm to m.
- Sample each axis with stride max(1, round(1.25 mm / spacing)). Retain the largest connected tissue
  component above -350 HU after two erosion iterations to reduce table connections. Open the
  [300,1800) HU mask with a 2×2×2 kernel and use its inner boundary voxels.
- Assume supine anatomy. Estimate the spine from the maximum of the axial bone count projection
  smoothed at 10 mm within 45 mm of the lateral body centre and posterior to the body centroid.
  Keep boundary points within ±23 mm laterally and ±38 mm anterior/posterior of that axis.
  Treat these as candidates. Ribs, scapulae, devices, pelvic bone and patient roll can bias selection.
- Reserve a separate bilateral region for validation. Search 32–85 mm laterally and -50 to +30 mm
  along P relative to the axis. Count both sides by slice and smooth their minimum at 12 mm.
  Use the peak below the first-third boundary of the spinal 1st–99th percentile span and retain
  ±45 mm around it. Require at least 100 candidates per side. These are putative iliac wings.
  Check for femurs or ribs visually. The central column can include sacrum, so the two point sets
  are spatially disjoint but anatomically related.
- Select the lowest median nearest-neighbour distance among scanner identity, median translation
  and in-plane median translation on up to 10,000 spinal points. Initialization assumes similar
  scanner orientation. A large rotation or repeated vertebral pattern can lead to a local minimum.
- Fit post to pre with point-to-point ICP. Grid cell centroids at 3 and 1.5 mm precede the original
  extracted points. Use up to 40,000 source points per level, NumPy default_rng seed 413 without
  replacement. Gates are 18, 8 and 4 mm, with 60, 80 and 100 iteration limits. Retain distances
  through the 85th percentile within the absolute gate. Require at least 35% overlap and 30 pairs.
  Solve each update by centred SVD with determinant +1, left-compose and stop at mean point motion
  below 0.001 mm. This tolerance describes numerical convergence only.
- Store T_post_to_pre as a 4×4 column-vector transform. Row arrays use p @ R.T + t.
  One proper rotation and translation preserve distances within the post scan and retain soft-tissue
  deformation relative to the skeleton. All thresholds are engineering assumptions for review.

## QC and outputs

Under `outputs/track_b/registration/$CASE/` (ignored), each run replaces the case's previous files.
Keep a separate local copy before changing a protocol. Restart the viewer after rerunning.

| File | Contents |
|---|---|
| registration.json | Native grids, transform, initialization scores, per-iteration history and untrimmed residuals |
| selection.npz | Native LPS spinal and pelvic candidate points for each phase and matching transform |
| contrast.json | Independent intensity comparison at a fixed transform |
| review.md | Matrix, convergence and before/after tables for local review |

Report untrimmed nearest-neighbour mean, median and P95 in mm for spine, pelvis and their union.
Forward queries go post to pre. Reverse queries expose unequal scan coverage. These are distances
between sampled bone boundaries, sensitive to thresholding, lattice spacing and partial coverage.
A global statistic may hide opposite regional changes.

The secondary check samples up to 10,000 pre boundary points per region plus six axial offsets
of ±2 mm per point. Compare linearly interpolated native HU clipped to [100,1200] on common support
before and after registration. Higher correlation and lower mean absolute error favour alignment.
This check never adjusts the transform. Its neighbourhoods share the same anatomical selection
and cannot substitute for blinded landmark annotation.

## Interactive acceptance checklist

1. Open **Registration**. Toggle the 3D fit and held-out selections separately. Pre is red and post cyan.
   Confirm that the central selection follows the spinal column and that the caudal bands contain
   both iliac wings. The display samples at most 60,000 points per group.
2. Use **Register post** to switch between identity in physical scanner space and the fitted transform.
   At 50% opacity coincident edges appear grey. At either endpoint inspect one native scan in grayscale.
   The registration controls affect this tab and its point clouds only. Other Phase 0 layers stay native.
3. Scroll axial, coronal and sagittal slices. Check separated vertebral endplates, spinous processes,
   sacrum and bilateral iliac contours. Use **Jump to pelvic candidates** then inspect both sides.
   Watch for a one-level shift, table contamination, scan truncation and disagreement between regions.
4. Review the local tables alongside the overlays. Record acceptance or concerns in ignored local notes.
   If a region worsens, check pose change, candidate selection and sampling before accepting.
   Do not optimize against abdominal deformation or approve solely on ICP convergence.

## Synthetic validation

Nine unittest cases passed in the Python 3.11 environment. They cover identity, inverse mapping,
recovery with known rotation and translation plus distant outliers, extraction on an anisotropic grid
with a nonzero origin, three-plane sampling and intensity checks, rotated resampling, invalid inputs, projected selection marks and a rolled synthetic skeleton with deliberately displaced candidates.
These tests establish geometry and basic numerical behaviour. Anatomical validity requires human review.

## Roll and identity checks

In a CPU allocation run `.venv/bin/python -m scripts.inspect_selection --case "$CASE"` to write
`anatomy.json`. This diagnostic does not change the selected points or the fit. It measures the angle
of the line joining left/right candidate medians in the L–P plane. This is a roll proxy conditioned on
the selected points, not a measured pose. It also checks the position of the central candidates in
approximately 25 mm slabs above the pelvic selection. On an approximately 1.5 mm grid it finds the
strongest posterior 350–1600 HU density peak (7 mm Gaussian smoothing) in the largest tissue cross
section without the original lateral search window. The supported fraction counts slabs where that
peak lies within 20 mm of the selected median. This is a heuristic. Shoulder blades and ribs can
dominate a broad search, particularly cranially. An offset warrants inspection rather than automatic
rejection or retuning. Toggle **Mark selected anatomy on slices** to see points within 1.5 mm of
each plane. Pre is green and post gold. Inspect each region separately using the 3D toggles.

For the current review, each ignored case directory contains a separate `identity.json` with
T_post_to_pre equal to the 4×4 identity in physical LPS mm. This retains the original scanner
relationship even when voxel grids differ. The viewer's unchecked **Register post** uses the
same identity. Never replace a reviewed rigid estimate with this reference. Preserve reviewed
files and checksums before any rerun. Keep case-specific observations in ignored assessment.md
files. Close initial alignment can produce mixed changes in tail, central and intensity measures.
Review regional changes and retain both alternatives for later sensitivity analysis without
selecting the transform by downstream performance.

## Step 5 — independent surface preparation protocol

Defined before simulation-error analysis. Registration remains provisional. Use the reviewed
Step 4 snapshot and retain scanner identity separately for future sensitivity analysis.
Never choose a segmentation, crop or transform by its agreement with a simulation.

### Anatomy and annotation requirements

- **Skin** is the outer body envelope. Inspect table contact, appendages, devices, open ports,
  and any air leaks. A wall label is neither a complete skin contour nor an inner surface.
- **Inner wall** is the inward-facing boundary of the abdominal compartment, including the wall
  adjacent to viscera where there is no gas. Review the diaphragm interface, posterior extent
  and caudal limit explicitly. Do not mesh both faces of the wall label as the target.
- **Abdominal viscera** is the external block envelope including hollow organs and their contents.
  The stomach and most bowel are missing from the manual organ set. The union of visible solid
  organ labels is incomplete. Decide posterior kidney and retroperitoneal inclusion, diaphragm
  contact and pelvic termination with an anatomical reviewer.
- **Gas** means free intraperitoneal gas. Separate lung, bowel lumen and external air even if
  thresholding connects them. Gas against organs is not the wall boundary.

Use Phase 0 export matching, spacing checks, layer corrections and CT-copy checks. Label numbers
are interpreted, not annotator-confirmed. Use corrected 23 and 24 as diaphragm and wall guides
and 25–30 as organ landmarks only. Inspect original layers when they overlap. No labels enter
the automatic candidates. For the missing structures, independently outline the abdominal compartment
and visceral block on native post CT with manual contours or nnInteractive prompts. Include positive
seeds across disconnected regions and negative seeds on lungs, external air, wall and bowel gas
as appropriate. Trace the inner wall through contact regions. Review orthogonal slices, including
the diaphragmatic dome and pelvis, and save reviewed masks with native grid metadata before approval.

### Candidate protocol

Sample the native post grid at integer strides max(1, round(1.5 mm / spacing)), starting at index
zero. Reuse Phase 0 rough regions. Keep the largest 6-connected tissue component above −500 HU,
fill holes in 3D and slice-wise along all axes, then retain the largest 6-connected region below
−900 HU inside that envelope as a gas hypothesis. Neither result is anatomically validated.
No Gaussian smoothing or mesh smoothing. Sampling may erase thin structures or connect nearby
air pockets. Review on original CT before deciding whether native-resolution correction is required.

Pad one background voxel, use marching cubes at 0.5 with unit index steps, remove padding offset,
then apply actual stride-scaled spacing and LPS origin. Only positive axis-aligned LPS grids are
supported. Apply the saved rigid post-to-pre transform once to vertices. Preserve all faces in
the candidate archive. Flag artificial cut boundaries on all six sides. For future evaluation
exclude padded caps, use common physical scan coverage with a proposed 20 mm end margin in
both native scan grids, and agree on a shared anatomical interval from pelvis to upper thorax.
Do not score unreviewed boundaries. No scoring is performed here.

Quality checks include voxel and mesh volume, components, border contact, edge topology,
orientation, finite coordinates, triangle area, Euler number and physical bounds.
Display simplification affects previews only. Native post CT and masks are inspected in the
post frame. The 3D preview is also native post for alignment with Phase 0. The archive uses
pre CT LPS mm. Missing structures have no array keys, never empty substitutes.

### Reproduce candidate review

Before first use, preserve the reviewed registration, identity and QC artifacts in an ignored
`step5_start/` subdirectory of the case registration directory. The preparation driver reads only
its registration.json and checks case, series, grid and rigid transform. This snapshot already
exists for the current review. Use a new snapshot location in the driver if the protocol changes.
Keep the working directory on the cluster. Run only for the case under review.

```bash
umask 077
mkdir -p outputs/logs
sbatch -p students --time=00:50:00 slurm/seg_report.sbatch "$CASE"
sbatch slurm/ground_truth.sbatch "$CASE"
# After both checks succeed
sbatch -p students slurm/viewer.sbatch "$CASE" 8096 --ground-truth
```

Preparation requests 4 CPUs and 24 GiB. See the Phase 0 report in outputs and the ignored
`outputs/track_b/ground_truth/$CASE/` directory. Repeated preparation replaces candidate files.

| File | Meaning |
|---|---|
| candidate_masks.npz | Boolean skin envelope and available gas candidate, post origin, spacing and stride |
| candidate_surfaces.npz | Full extraction with name_v and name_f arrays, pre LPS mm |
| cut_vertices.npz | name_cut_v aligned with vertices. Flag any face touching a flagged vertex |
| preview_post.npz | Native post preview, at most 120,000 faces per structure |
| qc.json | Frame, grid, transform, assumptions, per-structure status and diagnostics |

Open **Ground truth**. Scroll through all three native post planes. Use mask opacity, outline mode
and independent visibility for skin and gas. Compare with the pink manual guides one at a time.
The mask display uses nearest working-grid centres. Toggle 3D previews separately from mask overlays.
Phase 0 Viewer provides native pre and post label inspection. Registration and candidate review
are separate modes to avoid mixing native post and registered pre scene coordinates.

Fourteen synthetic tests passed, including anisotropic box bounds, padding and rotation, rejection
of invalid masks or transforms, absent gas and incomplete anatomy, and overlay indexing on each axis.
These checks do not certify segmentation. Keep both candidates provisional until anatomical review.

## Step 5 extension — Track B inference with shared anatomical guidance

This extension supersedes the earlier prohibition on using shared annotations for this workflow.
The original threshold-only run remains separate. These are **annotation-guided candidates**,
not a blinded segmentation or a reproduction of Track A's original prompts. No Track A transform,
ground-truth mesh, simulation output or error measurement enters the workflow.

### Source and method

Track A revision `0fe7b38` documents body cropping in scripts/bano_prepare.py and scripts/bano_nnint.py,
three-mask consensus in scripts/bano_innerwall.py, and compartment formation in scripts/bano_regions.py
and insufflation/regions.py. Its checks include wall distance in scripts/bano_mask_check.py.
Track A used full-resolution points and 2D boxes, iterative review, negative wall corrections and
separate kidney, bladder and bowel objects. Its original, corrected and independent masks were combined
with anatomical exceptions. The private prompts, exact pelvic plane, posterior box and intermediate masks
are absent from the shared handover. The Track A user environment and weight cache were not accessible.

Track B adapts these steps as follows.

1. Read the original post CT and only the **abdo** field plus grid metadata from the handover's
   final_masks/post_eval.npz. Verify the grid against the native CT. Record the archive SHA-256.
   The annotation incorporates earlier human decisions and an indirect dependence on Track A's pelvic cutoff.
   Recompute body from CT on the annotation grid. Crop native CT to body extent plus eight voxels.
2. Derive a separate 2D box for each maximal-area orthogonal section of the shared annotation.
   Run the local v2.0 model on the native crop with i,j,k order and a fresh interaction state for each box.
   After each box, use at most one negative and one positive correction at the deepest disagreement
   with the prior when its physical radius is at least 5 mm. These are automatic prompts. They are
   explicitly distinguished from later human corrections. Seed torch with 413. CUDA kernels can vary.
3. Aggregate positive voxels in native blocks at 50% occupancy, handling the crop offset. Fill 3D
   holes in each prediction, take a two-of-three majority and keep the largest component.
   This differs from Track A's manually corrected majority. The fallback uses the frozen abdo
   directly as its input block without model inference. Both paths use the same Track B postprocessing.
4. Use the first occupied axial prior plane as an approximate lower support limit. This does not
   recover the original oblique pelvic plane. Exclude the block from body air below −900 HU more
   than 2 mm from the exterior and keep the largest component. Close the visceral block with a
   3 mm physical ball, fill holes, constrain to body and support, and subtract gas. Close and fill
   the union with gas to derive the compartment. Fail on disconnected contents. No separate lung,
   floating bowel, kidney, bladder or posterior-box corrections were supplied. Review these explicitly.
5. Extract the **inner_wall** as the compartment boundary and **abdominal_viscera** as the block
   boundary using the original Track B extraction and provisional Track B transform. The compartment
   is a proxy including diaphragm and posterior interfaces. Its artificial pelvic end is not a wall.
   Store pelvic vertex flags separately from scan-edge flags. Wall distance is a descriptive boundary
   check, not anatomical thickness. The manual-label audit samples the original grid at the same
   strides, reporting fractions of each label inside each candidate. Agreement with the prompt prior
   cannot independently validate anatomy.

### Runtime and commands

The isolated Python 3.11 environment is outside the project lock. The tested versions are
nnInteractive 2.9.0, nnUNetv2 2.9.2, torch 2.8.0+cu126 and torchvision 0.23.0+cu126.
The installed package list is in ignored outputs/track_b/nninteractive-versions.txt.
The [official v2.0 checkpoint](https://huggingface.co/MIC-DKFZ/nnInteractive/tree/main/nnInteractive_v2.0)
is CC BY-NC-SA 4.0. Preserve LICENSE, dataset.json, plans.json, inference_info.json and
fold_0/checkpoint_final.pth under outputs/track_b/models/nnInteractive_v2.0.
The GPU job verifies the weight hash and uses local inference with Hugging Face offline mode.
No image, prompt or mask is sent to a service.

Use the reviewed case ID in CASE and TRACK_A_HANDOVER_ROOT in the local .env. Run from repository
root. Submit each stage after its inputs are ready. The original ground_truth case files are
untouched. Archive the new mode subdirectories and compartment intermediates before repeat runs
if prior edits or predictions must be retained. Do not edit prompts while inference is running.

```bash
umask 077
sbatch slurm/compartment.sbatch prepare "$CASE"
sbatch slurm/nninteractive.sbatch "$CASE"
sbatch slurm/compartment.sbatch nninteractive "$CASE"
sbatch slurm/compartment.sbatch fallback "$CASE"
# Once both exports are ready, in a CPU allocation with at least 16 GiB
.venv/bin/python -m scripts.check_compartment "$CASE"
sbatch -p students slurm/viewer.sbatch "$CASE" 8097 --ground-truth --candidate-source nninteractive
```

The GPU job requests one GPU, four CPUs and 32 GiB. CPU preparation and export request 24 GiB.
In outputs/track_b/compartment/CASE, inputs.json records the boxes, prompts.json records actual
interactions, predictions.npz contains the three votes, and work.npz and post_crop.npy stay private.
Under outputs/track_b/ground_truth/CASE, nninteractive/ and fallback/ each have candidate masks,
pre-frame meshes, native previews, QC, pelvic flags and label_checks.json. Switch the viewer command
to `--candidate-source fallback` to inspect the separate fallback. Omit the option for the original
threshold-only workflow.

### Review and point correction

Inspect the post CT first. Toggle the white Track A visceral outline separately from the green
prediction. Use the pink manual wall or diaphragm guide. Check at several axial levels, in particular
where the organs touch the wall. The wall audit button navigates to a disagreement without saving a point.
Disable filled masks when inspecting ambiguous boundaries.

Enable **Point crosshairs**. Sagittal, coronal and axial sliders set native i, j and k.
Confirm the crosshair in all three views before choosing **Include in viscera** for omitted organ
interior or **Exclude from viscera** for erroneously included wall, muscle or free gas. Place points
inside the intended tissue and away from ambiguous edges. Only an explicit save adds a point.
Undo removes the latest saved correction. Points are stored in the case's human_points.json.
They apply to all three model runs. Repeat the GPU and nninteractive export stages, then the
label check and restart the viewer. This interaction does not update an existing mask live.
If a compartment boundary remains ambiguous, obtain anatomical review rather than forcing a point.

Eighteen synthetic tests passed including box construction, crop-offset pooling, automatic
disagreement prompts and cavity nesting with bowel gas. Technical checks cannot approve anatomy.

### Recreating the isolated environment

Only if the environment is absent, with uv and the cluster's Python 3.11 available, use the public
CUDA wheel index for the pinned CUDA builds. Download the five model files from the official v2.0
folder linked above into the matching ignored directory, retaining the fold_0 subdirectory.
The Slurm script checks the published SHA-256 before loading the checkpoint.

```bash
NNENV=outputs/track_b/nnint_env
uv venv --python 3.11 "$NNENV"
uv pip install --python "$NNENV/bin/python" --index https://download.pytorch.org/whl/cu126 \
    --index-strategy unsafe-best-match 'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126' 'nninteractive==2.9.0'
uv pip check --python "$NNENV/bin/python"
```

## Step 5 refinement — posterior overreach and external protrusions

This is an experimental, subtractive update to the Track B nnInteractive masks.
The original masks retain their earlier annotation-guided initialization and approximate pelvic
cutoff. No new Track A annotation, registration or simulation is used to choose corrections.
The original candidate and its prompt and model outputs stay in place. The refined variant
is separate. These checks are in-sample, since anatomical labels inform both refinement and QC.

### Protocol

1. Load corrected post labels across Phase 0 layers at the original work-grid samples.
   Map the preserved post spinal candidate points to the same grid. Protect voxels within
   5 mm of all non-wall, non-diaphragm labels, including kidneys, vessels and other organs.
   This prevents losing already covered anatomy. It does not repair annotation gaps.
2. Within the original visceral mask, consider negative points only in labelled wall or
   diaphragm tissue between −120 and 200 HU or in dense bone (300 to below 1800 HU) within
   4 mm of spinal candidates. Define the near-spine region by a 40 mm distance to this bone.
   Prioritize the requested slice neighbourhood (±20 mm), then skeletal, paraspinal wall,
   other wall and diaphragm sites. Require interior distances of 3, 2, 3, 4 and 2.5 mm
   respectively. Suppress a 35 mm half-width box after each choice. Save actual prompts and
   their origins. No muscle classification from HU alone.
3. Initialize offline nnInteractive v2.0 with the original Track B block expanded to its
   native crop by repeating each pooling block. Apply the saved negative points and pool the
   updated prediction by majority. No annotation-agreement loss is optimized.
4. Permit predicted retractions within 6 mm of wall tissue, 3 mm of diaphragm tissue or
   10 mm of skeletal bone. Dense skeletal voxels and wall tissue more than 4 mm inside
   the wall mask near the spine are also exclusion evidence. Never subtract the entire
   diaphragm mask. Retract from existing boundaries. Retain the protected and remote regions.
   If a required fragment disconnects, grow it back through original voxels until connected,
   then verify containment and protection. This conservative rule can leave residual overlaps.
   Keep gas unchanged and retract the compartment by the same removals. Check nesting.
5. For skin, find the largest body core deeper than 5 mm. Only consider connected projections
   more than 7 mm away from the core, extending at least 15 mm from it with at least 22 mm
   span along one axis. Require a principal variance ratio ≥9 and transverse standard deviation
   below 4 mm. Skip any branch intersecting protected anatomy, annotated wall or compartment.
   This is a geometric suspicion of tubing. Thin appendages can mimic tubing and broad
   attachments can be missed. Inspect every proposed branch before acceptance.

### Reproduce and inspect

Set CASE and FOCUS to the case identifier and native post axial index under review.
In the existing environments, submit in order after the previous stage succeeds.

```bash
umask 077
sbatch slurm/compartment.sbatch labels "$CASE"
sbatch -p students -c 4 --mem=24G -t 00:25:00 -o outputs/logs/refine-%A.out -e outputs/logs/refine-%A.err \
  --wrap="OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.refinement_inputs $CASE $FOCUS"
sbatch slurm/nninteractive.sbatch "$CASE" refined
sbatch slurm/compartment.sbatch refined "$CASE"
sbatch -p students slurm/viewer.sbatch "$CASE" 8098 --ground-truth --candidate-source refined
```

The refinement workspace is outputs/track_b/compartment/CASE/refined. Review the
plan.json prompt list there. In outputs/track_b/ground_truth/CASE/refined, comparison.md and
comparison.json report original, raw model and final constrained measurements. Volumes measure
intersections in mL. Label percentages use the complete sampled label, and focal areas use the
working plane nearest the native index. profiles.npz stores per-section intersection areas in
mm² with native_k coordinates. Peak sites are actual overlap voxels on maximal-area slices.
Coordinate lists are private. The comparison viewer is read-only. Switch **Candidate** without
changing the slice, select a **Review site** and click **Jump to review site**. Enable red
removed voxels to compare changes directly. For skin, hide the internal structures. Select
**Kidneys** to check renal coverage separately. Gas, identity references and rigid transforms
are unchanged. Keep both versions provisional pending visual approval.

The 22 synthetic tests include external-branch protection, reconnection, region-specific negative
prompts, avoidance of remote edits, and coordinate localization. The initial CPU export rejected
a disconnected remote fragment. The revised export restored connectivity before writing the variant.
