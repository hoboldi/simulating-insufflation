# Pair A plan: simulation steps

Work plan for Pair A (simulation) in the insufflation project. Shows which steps depend on each other and which can run in parallel, so two people can split the work.

## Key principle: one interactive debug interface
Every step of the pipeline should be **visible and adjustable in one interactive interface**, not only run as scripts. Reasons:
- **Debuggable:** we can see at each stage what went wrong (bad segmentation, broken mesh, organs passing through the wall, wrong registration).
- **Adjustable:** all parameters (stiffness, pressure, fixed regions, attachments, gravity) can be changed live with sliders instead of editing code and re-running jobs.
- **Explainable:** for Max, the group and the final presentation we can show what the simulation does and why it gets a certain result.

What the interface should show, built up step by step together with the pipeline:

| Pipeline step | View in the interface |
|---|---|
| 0–1 · Data and regions | CT slices with segmentation overlay, regions colour-coded |
| 2 · Meshing | volume and surface meshes per region, toggle on/off |
| 3 · Simulation | live simulation with sliders for all parameters, play/pause/reset |
| 4–6 · Evaluation | simulated surface vs. post-insufflation CT, error colour map, numbers per structure |
| 8–9 · Benchmark | switch between the 16 pigs, table of errors |
| 11 · Tuning | Pair B's point cloud overlaid on the simulated surface, tuning progress |

**Options:** build on Max's Newton app ("The abdomen, in your hands") if we get access, or build our own with a browser-based 3D viewer such as **viser** (Python, runs on the cluster, opened in the local browser via SSH port forwarding). To be decided with Max.

**Rule:** a step only counts as done when its result can be inspected in the interface. Effort: roughly 10–20 h shared, spread over the steps rather than as one block.

## What the simulation needs
- **Input:** pre-op CT + segmentations. The model is built from these.
- **Evaluation only:** post-insufflation CT. Never used as input.
- **Not needed for the baseline:** laparoscope videos. They only come in at the tuning step, via Pair B's point clouds. The simple "camera must lie inside the gas" check needs only the tracked camera poses, not the video frames.

## Where SOFA or Newton is needed
- **Needed in:** step 3 (set up the simulation), steps 7, 8, 12 (run it), step 10 (change the model), step 11 (tuning loop, where Newton's differentiability could help).
- **Not needed in:** steps 0–2, 4–6 and 9. These use standard Python tools (nibabel/SimpleITK, scikit-image, fTetWild/TetGen, trimesh/Open3D, scipy, pandas).
- **Decide SOFA vs. Newton before step 2**, because the mesh has to be in a format the simulation library can read.

## Phase 0: Shared start (both, short)
- **Step 0 · Setup:** set up the environment and load **one** pig: pre-op CT, post-insufflation CT, segmentations. Understand the data formats. Start the interface skeleton with a CT + segmentation view.

## Phase 1: Two parallel tracks

### Track A: build the model (person 1)
- **Step 1 · Define regions:** derive abdominal wall, abdominal viscera, thoracic viscera and diaphragm from the segmentations.
- **Step 2 · Meshing:** tetrahedral volume mesh and surface mesh per region. *Needs step 1.*
- **Step 3 · Set up the simulation:** materials, fixed back, pressure on the inner wall, gravity, contact. *Needs step 2, but can be prototyped in parallel on a simple test body such as a sphere.*

### Track B: build the evaluation (person 2)
- **Step 4 · Register the CTs:** align pre-op and post-insufflation CT, e.g. on the spine, so both share one coordinate frame.
- **Step 5 · Ground truth and metric:** extract the ground-truth surfaces from the post-insufflation CT and define the metric (distance per structure). *Needs step 4.*
- **Step 6 · Evaluation script:** mesh in, error numbers and colour map out. Can be tested right away with the **unchanged pre-op mesh**. This is also the "do nothing" baseline every simulation has to beat.

## Phase 2: Merge (sequential)
- **Step 7 · First end-to-end run** on one pig. *Needs steps 3 and 6.*
- **Step 8 · Automate and scale** to all 16 pigs as SLURM batch jobs. *Needs step 7.*
- **Step 9 · Benchmark and error analysis:** where and why the simulation is off. *Needs step 8.*

## Phase 3: Parallel again
- **Step 10 · Improvements:** one idea per person, e.g. stiffness per organ or attachment points. *Needs step 9.*
- **Step 11 · Tuning interface for Pair B:** make parameters settable from outside, measure the distance to a point cloud, add a search loop. Can start **right after step 7**, using fake point clouds sampled from the post-insufflation CT, so no waiting for Pair B.
- **Step 12 · Human cases**, qualitative only. *Needs step 8, independent of steps 9 to 11.*

## Phase 4: Together with Pair B
- **Step 13 · Evaluation with vs. without video tuning** on the pigs. *Needs step 11 and real point clouds from Pair B.*

## Effort estimate (hours per person)

| Step | Person 1 (model) | Person 2 (evaluation) |
|---|---|---|
| 0 · Setup + data | 3–6 h | 3–6 h |
| 1 · Regions | 6–12 h | |
| 2 · Meshing | 4–8 h | |
| 3 · Simulation setup | 10–20 h | |
| 4 · CT registration | | 4–8 h |
| 5 · Ground truth + metric | | 4–8 h |
| 6 · Evaluation script | | 4–8 h |
| 7 · First run (together) | 4–8 h | 4–8 h |
| 8 · Scale to 16 | 3–5 h | 3–5 h |
| 9 · Benchmark + analysis | 2–4 h | 3–6 h |
| 10 · Improvements (one idea each) | 8–15 h | 8–15 h |
| 11 · Tuning interface | | 8–15 h |
| 12 · Human cases | 3–6 h | |
| 13 · Evaluation with/without video (together) | 2–4 h | 2–4 h |
| Debug interface (shared, spread over steps) | 5–10 h | 5–10 h |
| **Total** | **ca. 50–100 h** | **ca. 50–100 h** |

About 5 working weeks until mid to late January, so roughly 10–20 h per week and person. Track B finishes Phase 1 earlier, so person 2 can then help with step 3 or start step 11.

**Risks that make it longer:** abdominal wall and diaphragm not segmented (step 1), installing SOFA on the cluster without admin rights, simulation instabilities and organs passing through the wall (steps 3 and 7).
**What makes it shorter:** if Max's Newton app already handles regions, pressure, contact and the interface, steps 1, 3 and the debug interface shrink a lot.

## Summary
- **Parallel:** Track A (steps 1 to 3) vs. Track B (steps 4 to 6), later steps 10, 11 and 12.
- **Bottleneck: step 7.** Everything depends on the first complete run on one pig, so keep the first version deliberately simple.
- **Interface to Pair B:** a point cloud of the visible surfaces in CT coordinates. Agree on the format early.
- **Every step visible in the debug interface.**
