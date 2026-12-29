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
| `scripts/vision/video_vs_ct.py` | side-by-side movie: video left, CT seen from the tracked pose right (Slurm, CPU) |
| `src/insufflation/data/cases.py` | `AtlasCase`: loads a case folder |
| `src/insufflation/data/poses.py` | `FramePoses` and the pose loaders |
| `src/insufflation/data/ct.py` | `CTVolume`: HU lookup, ray walking, surface normals |
| `src/insufflation/geometry/camera.py` | pinhole camera with distortion |
| `src/insufflation/geometry/transforms.py` | `Pose` |
| `src/insufflation/viz/video_ct.py` | overlay, CT slices, 3D scene |
| `cluster/slurm/unproject_to_ct.sbatch` | CPU job for the full run |
| `cluster/slurm/video_vs_ct.sbatch` | CPU job for the side-by-side movies |

## Run

```bash
uv sync --group vision                                   # login node, before submitting
uv run --no-sync python scripts/vision/explain_chain.py --case data/<case>/<case>_training --frame 39:2873
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/unproject_to_ct.sbatch
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/unproject_to_ct.sbatch --frame 39:5000 --frame 37:100
```

Results go to `outputs/porcine/<case>/unproject_to_ct/` (gitignored, stays on the cluster).

## Side-by-side movies

```bash
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/video_vs_ct.sbatch --run 16:0:294       # clip 16, frames 0-294
CASE_DIR=data/<case>/<case>_training sbatch cluster/slurm/video_vs_ct.sbatch --run 37 --every 2    # whole clip, real time
```

Output: `outputs/porcine/<case>/video_vs_ct/*.mp4` (H.264). About 0.2-0.6 s per drawn frame on 2 CPUs.

Key findings, case 10:

- The pose chain is correct: it matches the dataset's export to 0.0001 mm / 0.0000°, and the image is not mirrored.
- The timing is correct: image motion predicted from the poses matches the measured motion best at the 200 ms lag
  (direction agreement 0.98).
- The focal length is about right: rescaling it improves the match only slightly (best at 0.8-0.9).
- The camera stays in the gas, also after the table tilt at 104:19 (clip 37).
- The CT side moves in steps: poses update at about 12.5 Hz and are not interpolated yet.
- What still differs is mostly real tissue change (bowel, breathing, instruments, gravity) and the CT's limits
  (~1 mm voxels, touching bowel loops merge).
- The close-up view magnifies small placement errors: 1 mm at 3 cm depth is about 40 px.
- For motion checks use DIS optical flow; Farneback measures only 8-19 % of the true motion on these frames.
