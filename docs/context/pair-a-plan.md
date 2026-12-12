# Pair A plan: simulation steps

Work plan for Pair A (simulation) in the insufflation project. Shows which steps depend on each other and which can run in parallel, so two people can split the work.

## What the simulation needs
- **Input:** pre-op CT + segmentations. The model is built from these.
- **Evaluation only:** post-insufflation CT. Never used as input.
- **Not needed for the baseline:** laparoscope videos. They only come in at the tuning step, via Pair B's point clouds. The simple "camera must lie inside the gas" check needs only the tracked camera poses, not the video frames.

## Phase 0: Shared start (both, short)
- **Step 0 · Setup:** set up the environment and load **one** pig: pre-op CT, post-insufflation CT, segmentations. Understand the data formats.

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

## Summary
- **Parallel:** Track A (steps 1 to 3) vs. Track B (steps 4 to 6), later steps 10, 11 and 12.
- **Bottleneck: step 7.** Everything depends on the first complete run on one pig, so keep the first version deliberately simple.
- **Interface to Pair B:** a point cloud of the visible surfaces in CT coordinates. Agree on the format early.
