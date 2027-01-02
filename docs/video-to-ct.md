# Video frames in the CT (Pair B)

Places a laparoscope frame in the post-insufflation CT: each pixel becomes a viewing ray, the ray is moved
into the CT through the tracking chain, and it is walked through the CT to the first tissue after the gas.

```
                 tracking camera
   tracked,     /               \     tracked,
   every frame v                 v    every frame
     laparoscope array       patient array
            | hand-eye             | registration
            v once                 v once
     laparoscope camera            CT
```

A point the camera sees reaches the CT in four moves (`FramePoses.camera_to_ct`, `data/poses.py`):

```python
points = cam_to_lap_array.apply(points)          # hand-eye calibration
points = lap_array_to_tracker.apply(points)      # tracked
points = patient_array_to_tracker.undo(points)   # tracked, walked backwards
points = patient_array_to_ct.apply(points)       # registration
```

| Pose | From the dataset (`<case>.h5`) |
|---|---|
| `cam_to_lap_array` | `t_tracker_to_cam` followed by `t_hand_eye_correction`, then inverted |
| `lap_array_to_tracker` | `T_tracker_world`, per frame |
| `patient_array_to_tracker` | `T_phantom_world`, per frame |
| `patient_array_to_ct` | `T_pig_CT`, registered to the **post**-insufflation CT |

Everything is in mm, right-handed. Camera frame: OpenCV (x right, y down, z forward). CT: LPS (+x left,
+y posterior, +z superior). The dataset stores tracked poses for a Unity viewer (metres, y and z swapped);
`pose_from_unity` swaps them back. Tracking runs about 200 ms (10 frames) ahead of the video, so video frame
`i` uses the tracking sample from frame `i - 10`.

Naming: `a_to_b.apply(p)` moves points from frame `a` into frame `b`. This is the same thing as the
`T_b_a` of the README convention.

## Where the code is

| File | What it does |
|---|---|
| `scripts/vision/unproject_to_ct.py` | the full run: poses, rays, CT points, figures (Slurm) |
| `scripts/vision/explain_chain.py` | prints the four poses for one frame, follows a pixel to the CT and back, checks against the dataset (login node is fine) |
| `scripts/vision/show_slices.py` | CT slice views and a scroll GIF (compute node) |
| `src/insufflation/data/cases.py` | `AtlasCase`: loads a case folder |
| `src/insufflation/data/poses.py` | `FramePoses` and the pose loaders |
| `src/insufflation/data/ct.py` | `CTVolume`: HU lookup, ray walking, surface normals |
| `src/insufflation/geometry/camera.py` | pinhole camera with distortion |
| `src/insufflation/geometry/transforms.py` | `Pose` |
| `src/insufflation/viz/video_ct.py` | overlay, CT slices, 3D scene |
| `cluster/slurm/unproject_to_ct.sbatch` | CPU job for the full run |
| `scripts/vision/run_depth.py` | DA3 depth per window of frames, points in the CT, comparison with the CT (Slurm, GPU) |
| `scripts/vision/reconstruct_case.py` | every frame of a case in the CT (CT depth or DA3 depth), fused, compared with the CT surface |
| `src/insufflation/vision/depth/mono.py` | `DepthAnything3`: frames + K + tracked poses -> depth in mm |
| `src/insufflation/vision/depth/windows.py` | picks windows of frames in which the camera moves enough |
| `src/insufflation/vision/depth/scale.py` | DA3 depth vs CT depth: scale error, relative error |
| `src/insufflation/evaluation/metrics.py` | `CavitySurface`: signed distance of points to the wall of the insufflated cavity |
| `src/insufflation/vision/reconstruction/fusion.py` | `VoxelGrid`: many frames' points fused into one sparse voxel grid |
| `scripts/vision/reconstruct_aligned.py` | DA3 chunks of a few clips aligned to each other and fused into one wall |
| `src/insufflation/vision/reconstruction/align.py` | small pose corrections per chunk, so overlapping walls coincide |
| `src/insufflation/vision/reconstruction/tsdf.py` | many posed depth maps fused into one surface (TSDF) |
| `src/insufflation/geometry/depth.py` | depth map <-> 3D points; reads a depth map along rays |
| `src/insufflation/data/ct.py` (`cast_rays`) | CT depth for pixels (shared by both scripts) |
| `cluster/slurm/run_depth.sbatch` | GPU job for `run_depth.py` |
| `cluster/slurm/reconstruct_case_{ct,da3,merge}.sbatch` | array jobs for `reconstruct_case.py`, and the merge |

## Run

```bash
uv sync --group vision                                   # login node, before submitting
uv run --no-sync python scripts/vision/explain_chain.py --case data/<case>/<case>_training --frame 39:2873
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/unproject_to_ct.sbatch
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/unproject_to_ct.sbatch --frame 39:5000 --frame 37:100
```

Results go to `outputs/porcine/<case>/unproject_to_ct/` (gitignored, stays on the cluster).

## Depth from the video (DA3)

Above, the depth along each ray comes from the CT. `run_depth.py` gets it from the video instead,
with Depth Anything 3 (DA3), so the CT is only needed to check the result.

DA3 takes several frames of one scene at once. We also give it each frame's camera -> CT pose from
the chain above, and K. The mm scale always comes from the tracked camera poses. DA3 predicts depth and its own camera poses in its own unit, then fits its
camera path to the tracked one (a similarity: rotation, shift, scale). The scale of that fit turns
its depth into mm. Frames are undistorted first, because DA3 assumes a pinhole camera. The depth
maps therefore belong to the undistorted image (`DepthFrames.camera`: same K, no distortion).

The scale is only as good as the camera motion in the window. If the camera moves 3 mm, the ratio
of the two paths is mostly tracking noise. `find_windows` therefore picks windows of 16 frames,
0.3 s apart, in which the camera moves 20–80 mm. On case 10 the median such window moves only
~6–10 mm, so these are the better quarter. Two numbers in `stats.json` say how far to trust a window:

| Field | Meaning |
|---|---|
| `camera_moved_mm` | size of the camera's path in the window (the baseline) |
| `camera_path_error_mm` | how far DA3's camera positions are from the tracked ones after the fit |
| `compared_with_ct.median_ratio` | DA3 depth / CT depth on the middle frame (1 = scale right) |
| `compared_with_ct.abs_rel_after_scaling` | shape error left once the scale is fixed |
| `compared_with_ct.oracle_scale_from_ct` | the scale that would match the CT best (upper bound) |

### Comparison with the CT surface

With `--compare-ct` (the default), every point of every frame of the window (`points.npz`) is
measured against the post-insufflation CT: its signed distance to the wall of the insufflated
cavity (`evaluation/metrics.py: CavitySurface`). The cavity is the connected gas (HU < -500) that
holds the tracked cameras, so bowel gas, lungs and room air don't count. The distance comes from a
distance transform of that gas on the CT grid, with about half a voxel of accuracy. The sign:

| Signed distance | Meaning |
|---|---|
| < 0 | the point is in the gas, in front of the real surface: DA3 too shallow |
| > 0 | the point is beyond the wall, in tissue: DA3 too deep |

As a check, the CT ray-cast points of `unproject_to_ct.py` come out at +0.15 mm median (all within
0.8 mm). Fields in `stats.json` under `compared_with_ct_surface`:

| Field | Meaning |
|---|---|
| `signed_mm` | percentiles of the signed distance (median: overall too deep / too shallow) |
| `median_abs_mm` | typical distance to the surface, either side |
| `share_within_mm` | share of points within 2, 5, 10 mm of the surface |
| `share_in_gas_beyond_2mm`, `share_in_tissue_beyond_2mm` | share clearly in front of / behind it |
| `median_signed_mm_per_frame` | median per frame of the window: drift from the middle frame outwards |
| `share_of_cameras_in_cavity` | how many of the window's cameras lie in the cavity (should be 1) |

`summary.json` holds the medians over the windows (`overall`).

Outputs per window, in `outputs/porcine/<case>/depth_da3/<clip>_<frame>/`:
`depth.npz` (depth maps, every 2nd pixel, plus K and poses), `points.npz` (every 8th pixel of every
frame as a CT point, with its colour), `stats.json`, and with `--compare-ct`
`depth_vs_ct.png`, `points_vs_ct.png`, `compare_ct.npz` (depth on the middle frame) and
`surface_distance.png`, `surface_distance.npz` (every point vs the CT surface).

```bash
uv run --no-sync hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1    # login node, once (~6.5 GB)
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/run_depth.sbatch                 # picks windows
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/run_depth.sbatch --frame 0:970   # a window you choose
```

Settings are in `configs/vision/depth_mono.yaml`. The job sets `HF_HUB_OFFLINE=1`, so it uses the
cached weights, and `CUDA_DEVICE_ORDER=PCI_BUS_ID`: on nodes with two kinds of GPU, torch otherwise
picks the wrong one (a 12 GB TITAN X, too small for DA3). It stops if the GPU has less than 20 GB.

## Whole case (CT depth vs DA3 depth)

`reconstruct_case.py` puts every tracked frame of a case into the CT and fuses the points into one
1 mm voxel grid (`vision/reconstruction/fusion.py`: mean position, mean colour, how many frames saw
each voxel, when). Two sources of depth, each in `outputs/porcine/<case>/reconstruct_case/<source>/`:

| Source | Depth from | mm scale from |
|---|---|---|
| `ct` | casting each pixel's ray through the CT (as `unproject_to_ct.py`) | the CT: the reference for what the camera saw |
| `da3` | DA3, told the tracked poses | the tracked camera motion within each chunk |

DA3 runs on chunks shaped like the windows above (16 frames 15 apart, 4.8 s; `windows.py: chunk_blocks`):
15 such chunks, shifted by one frame, cover 240 consecutive frames, so every frame is in one chunk.
A chunk whose camera moved less than 20 mm or more than 80 mm (the window settings) is skipped: its
scale would be mostly tracking noise, or its frames would not overlap. The camera is still for much of
a case, so on case 10 only about 20% of frames are in a kept chunk (35% with `--min-baseline-mm 10`,
50% with `--spacing 50 --min-baseline-mm 10`). Fewer frames does not mean less surface: a still camera
keeps seeing the same tissue. Clips differ: clip 0 moves fast, and there most chunks move *more*
than 80 mm. Every 16th pixel becomes a point.

Frames whose tracked camera is not at least 2 mm inside the CT's insufflated cavity are skipped,
for both sources. On case 10, 50 frames at the start of clip 0 (2939.46–2941.6 s) have the camera on
the wall or up to 17 mm into tissue, jumping in and out within fractions of a second: the camera
pressing into the wall (the CT is static), or the tracking briefly off. Their rays cross tissue first
and stop at other gas (bowel, the port): floaters up to 150 mm behind the cavity wall. Every 10 s of video one frame's DA3 depth
is compared with the CT's along the same rays.

The merge measures every voxel's signed distance to the CT cavity wall, as above. For `ct` this is
about 0 by construction; for `da3` it is the result. With the `ct` grid present, the `da3` merge also
says how much of what the camera saw DA3 reconstructed.

```bash
CASE_DIR=data/<case>/<case>_training
ct=$(sbatch --parsable cluster/slurm/reconstruct_case_ct.sbatch)     # CPU, 16 tasks
da3=$(sbatch --parsable cluster/slurm/reconstruct_case_da3.sbatch)   # GPU, 8 tasks
m0=$(sbatch --parsable --dependency=afterok:$ct cluster/slurm/reconstruct_case_merge.sbatch --source ct)
sbatch --dependency=afterok:$da3:$m0 cluster/slurm/reconstruct_case_merge.sbatch --source da3
```

Add `--clips 0` (and `--out ...`) to every job for a quick run on one clip.

Per source: `fused.npz` (the grid), `fused.ply` (CloudCompare/MeshLab, with a `frames` scalar),
`views.png` (front, right, above), `vs_ct.png` (coloured by signed distance to the CT surface),
`surface_distance.npz`, `stats.json`, `parts/` (one grid + log per array task). DA3 also:
`compared_with_ct.json` (the sampled frames). In `stats.json`:

| Field | Meaning |
|---|---|
| `frames_camera_outside_cavity` | frames skipped because the camera was not in the cavity |
| `chunks.share_of_frames_covered` | share of frames in a chunk that was kept |
| `chunks.skipped` | why the other chunks were skipped, counted |
| `compared_with_ct.median_ratio` | DA3/CT depth on the sampled frames (1 = right scale) |
| `compared_with_ct_surface.all_voxels`, `.voxels_seen_in_5+_frames` | signed distance to the CT surface, fields as above |
| `vs_ct_reconstruction.distance_to_ct_reconstruction_mm` | DA3 voxel to the nearest `ct` voxel |
| `vs_ct_reconstruction.share_of_ct_reconstruction_covered_within_3mm` | how much of what the camera saw DA3 also has |

## One wall (aligned chunks): the standard DA3 pipeline

Above, every chunk sits where the tracking puts it, so the same wall appears many times, a few mm apart.
`reconstruct_aligned.py` removes that in two stages: `depth` saves DA3's depth maps, `fuse` corrects each
chunk's pose a little so that overlapping walls coincide (`align.py`), then averages them into one surface
(`tsdf.py`). The tracked poses and DA3's pose-based scale stay in charge: corrections are held close to zero.

The CT does not shape the surface. It is used to compare the result, to skip frames whose camera is outside
its cavity (as `reconstruct_case.py`), and its registration places the surface in CT coordinates. With
`--keep-all-frames` no frame is skipped: on these clips the result is practically the same (1063 frames
instead of 998, gap 1.3 mm, 5.6 mm to the CT wall).

```bash
CASE_DIR=data/<case>/<case>_training
d=$(sbatch --parsable cluster/slurm/reconstruct_aligned.sbatch depth --clips 0-12)
sbatch --dependency=afterok:$d cluster/slurm/reconstruct_aligned.sbatch fuse --clips 0-12 --name aligned
```

Case 10, clips 0-12 (142 chunks, 998 frames fused). Gaps are measured on frames the solver did not see:

| | As tracked | Aligned |
|---|---|---|
| wall gap between chunks, median / p90 | 4.4 / 11.3 mm | 1.3 / 4.9 mm |
| same, between different clips | 4.5 / 11.3 mm | 1.5 / 5.7 mm |
| surface with a second wall 4-20 mm away (`double_wall_share`) | 16% | 10% |
| median distance to the CT wall | 5.8 mm | 5.6 mm |

- **Only for clips between which the anatomy did not change** (default `--clips 0-12`, chosen on case 10;
  choose again for other cases). From about clip 13 on, surgery has moved the
  bowel: that is not one wall, and the CT is no longer a reference for it.
- **Don't raise `--evidence` (30) much.** Without that limit the chunks agreed even better (1.0 mm) but had
  turned by about 20 degrees, and the depth error against the CT tripled. Check `chunk_rotation_deg`.
- **Scale is not corrected per chunk**: chunks can also agree at a wrong scale.
- One shared hand-eye + time-offset correction (`--shared`) alone did not close the gaps (4.3 -> 4.1 mm),
  and clips 0-9 and 10-12 asked for different ones. It is off by default.
