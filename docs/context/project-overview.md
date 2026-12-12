# Project overview: Simulating insufflation

AI in Surgery practical course, TUM, WS 26/27. Team: simulation pair (Pair A) and 3D vision pair (Pair B).
Written in our own words from the kick-off material.

## Goal

When the abdomen is insufflated with CO2, the wall lifts and the organs shift by centimetres, so the preoperative CT no longer matches the patient. We want to:

1. simulate this change starting from the pre-insufflation CT,
2. measure how close the simulation gets to real post-insufflation CTs,
3. use the laparoscope video to make the simulation patient-specific.

Longer-term interest: combining physics simulation (NVIDIA Newton) with 3D computer vision on surgical video. Insufflation is the first use case because nothing has been cut yet, a single process drives the deformation, and real ground truth exists for the pigs.

## Data (high level)

- **Porcine:** 16 procedures, each with a CT before and after insufflation and a tracked monocular laparoscope video. Ground truth = post-insufflation CT plus laparoscope poses (which must lie inside the gas cavity). Organ segmentations are being added.
- **Human:** a few cases (more coming). Preoperative contrast CT only, organ segmentations, tracked stereo laparoscopes (metric depth). No insufflated CT, so no ground truth, and registration quality varies.
- **All data stays on the chair's cluster.** Never copy data, derived images or patient/animal-specific outputs into this repo.

## Steps

1. **Reproduce Bano et al. 2012 on the pigs:** start from the pre-insufflation CT, find where the method struggles, improve until close to the post-insufflation CT, then benchmark across all pigs.
2. **Apply to the human cases:** qualitative only (no ground truth).
3. **Reconstruct the real insufflation from video** (in parallel to 1 and 2): reconstruct the first minutes of surgery, compare with the simulation, tune simulation parameters so the simulated insufflation matches what the camera sees.
4. **Proper evaluation on the pigs:** simulation with vs. without video refinement, against the post-insufflation CT.

Immediate next steps:
- Simulation: get to know the dataset, replicate Bano et al. on it.
- Vision: get to know the dataset (video/CT visualiser), basic tests with Depth Anything 3, unproject into CT.

## Pair A reading (simulation)

- Shared basics: how FEM works (mesh, stiffness, boundary conditions, material parameters, time integration).
- DejaVu (Haouchine et al., MICCAI 2017): simulation setup and coupling with a real surgical image. See `dejavu-2017.md`.
- Material point method vs. FEM, with EndoGSim as an example. See `endogsim.md`.
- Bano et al. (MICCAI 2012) plus anatomical background: what gets insufflated, which organs sit inside or behind the peritoneal cavity, how Bano models and validates. See `bano-2012.md`.

## Pair B reading (vision, for reference)

- Pinhole camera, intrinsics/extrinsics, projecting points to pixels and depth maps back to 3D.
- BridgeSplat (MICCAI 2025): 3D vision + CT on the same porcine data setup.
- Depth Anything 3 and FoundationStereo: monocular vs. stereo depth, why monocular depth needs the tracked poses for scale.

## Working style

- Understand the basics before coding ("no blind vibecoding").
- Agents (Claude Code etc.) are encouraged for understanding papers, writing slides (Marp, manim) and code.
