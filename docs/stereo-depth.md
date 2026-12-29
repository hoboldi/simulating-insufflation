# Stereo depth with FoundationStereo (Pair B, human cases)

The human cases have stereo laparoscopes, so their depth can be measured instead of guessed: FoundationStereo
(Wen et al., CVPR 2025) takes one stereo pair, the left and right image of the same instant, and returns a dense
disparity map (how far each point shifts between the two images). With the baseline B between the two cameras
and the focal length fx of the rectified left camera,

```
Z = fx * B / d        (Z in the unit of B: mm here)
```

so the depth is metric. Each pair is independent: there is no video window to choose, and every frame can be used
or skipped. Merging many frames into one model is a later step that needs the tracked poses.

The porcine videos are monocular, so this does not apply to them (see `video-to-ct.md` and `reading/B2-depth.md`).

## Where the code is

| File | What it does |
|---|---|
| `third_party/FoundationStereo` | NVIDIA's code, submodule at `6e88068`, unchanged |
| `src/insufflation/vision/depth/stereo.py` | `FoundationStereoModel`, `StereoCalibration` (rectification), `load_calibration`, `disparity_to_depth` |
| `src/insufflation/geometry/depth.py` | `unproject` (depth map -> points), `write_ply` |
| `scripts/vision/stereo_depth.py` | test run on one pair or two folders: preview, depth, cloud, checks |
| `configs/vision/depth_stereo.yaml` | defaults (iterations, hierarchical, scale, depth clip) |
| `cluster/slurm/stereo_depth.sbatch` | GPU job, 1x RTX 3090, 4 CPUs, 16 GB, 30 min |

## Setup (once per machine)

```bash
git submodule update --init third_party/FoundationStereo
# weights: see third_party/README.md; on the IFL cluster, e.g. in configs/paths.yaml:
#   foundation_stereo_ckpt: /home/guests/emilian_denkov/fstereo/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth
uv sync --group vision
```

## Run

```bash
# 1. the setup check, on FoundationStereo's own demo pair (not our data)
STEREO_PYTHON=$HOME/fstereo/FoundationStereo/.venv/bin/python sbatch cluster/slurm/stereo_depth.sbatch

# 2. a human case: frames as two folders with matching file names, plus the stereo calibration
sbatch --job-name=stereo-<case> cluster/slurm/stereo_depth.sbatch \
    --left-dir <frames>/left --right-dir <frames>/right --calib <case>/stereo.yaml \
    --name human/<case> --every 25 --max-depth-mm 300
```

Above 1000 px image width the model runs coarse-to-fine (`--hierarchical auto`); `--scale 0.5` halves the images
if the GPU runs out of memory.

## Calibration files

| Format | Contents |
|---|---|
| `.txt` (FoundationStereo's) | line 1: the 9 numbers of K, row by row; line 2: baseline in **metres**. For pairs that are already rectified. |
| `.yaml` / `.json`, rectified | `K_left` (3x3), `baseline_mm` |
| `.yaml` / `.json`, raw pair | `K_left`, `dist_left`, `K_right`, `dist_right`, `R` (3x3), `T_mm` (3): the output of `cv2.stereoCalibrate`, with `x_right = R @ x_left + T`. The pair is undistorted and rectified on the fly. |

FoundationStereo needs rectified, undistorted images with the left image really on the left (its README warns not
to swap them).

## Output

`outputs/stereo_depth/<name>/<pair>/`: `preview.jpg` (rectified left | disparity | depth), `depth_mm.npy`,
`disparity.npy`, `cloud.ply` (mm, camera frame of the rectified left camera: x right, y down, z forward; opens in
MeshLab or CloudCompare), `stats.json`; plus `summary.json` for all pairs.

What to look at in `stats.json`:

- `row_offset_px`: median row difference of ORB feature matches between the rectified images. Below ~1 px means
  the rectification is right; several px means the calibration does not fit the images.
- `feature_agree_px`: median difference between the matches' own left-right shift and the network's disparity at
  the same pixels. Around 1 px is good. This is a consistency check, not ground truth.
- `depth_mm_p1_p50_p99`: for laparoscopy expect a few cm to a few tens of cm.
- `valid_fraction`: share of pixels with depth (the left strip the right camera cannot see is always missing).

## Open issues

- **GPU environment.** `uv.lock` installs torch 2.15 built for CUDA 13; the IFL GPU nodes ran driver 535
  (CUDA 12.2) in December 2026, which is too old for CUDA 13. Untested, but the project env most likely cannot use
  the IFL GPUs until torch comes from a CUDA 12 index (see the cluster notes: `torch<2.15` from the cu126 index).
  This affects DA3 as well. Until it is settled, run with `STEREO_PYTHON` set to FoundationStereo's own venv
  (Python 3.11, torch 2.4.1, tested on corellia's RTX 3090).
- **open3d on the login node.** `open3d` crashes there with "Illegal instruction" (the login node's CPU has no
  AVX2). The scripts here do not import it; FoundationStereo's own demo does.
- **First run downloads** two backbones: `timm/edgenext_small` from the Hugging Face hub and DINOv2 through
  `torch.hub` from GitHub. The compute nodes had internet in December 2026.
- **Human cases:** the calibration format and the frame export of the human data are not set up yet; the script
  takes plain image folders so that any export can be plugged in.
