"""Place laparoscope video frames in the post-insufflation CT.

For each frame:
  1. get the four poses of the tracking setup at that moment (data/cases.py, data/poses.py)
  2. turn each sampled pixel into a viewing ray (geometry/camera.py) and move the ray into the CT
  3. walk along each ray through the CT until it hits tissue (data/ct.py): pixel -> CT point
  4. draw the figures (viz/video_ct.py)

Loads the 1.3 GB CT, so run it through Slurm:
    CASE_DIR=<path to the <case>_training folder> sbatch cluster/slurm/unproject_to_ct.sbatch [--frame clip:frame ...]
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from insufflation.data.cases import AtlasCase
from insufflation.data.ct import GAS_HU, CTVolume, load_body_surface
from insufflation.data.poses import FramePoses
from insufflation.paths import output_root
from insufflation.viz import video_ct as figures

# Frames where the camera barely moves (case 10), so being a few ms off in time does not matter.
DEFAULT_FRAMES = ["39:2873", "37:6467", "49:5018"]


def main():
    args = parse_args()
    case = AtlasCase(args.case)
    ct = CTVolume(case.ct_path)
    out = Path(args.out) if args.out else output_root() / "porcine" / case.folder.name / "unproject_to_ct"
    out.mkdir(parents=True, exist_ok=True)

    check_camera_is_in_gas(case, ct, out)
    body = load_body_surface(case.body_mesh_path)
    camera_path = case.camera_positions_in_ct(every=50)

    for text in args.frame or DEFAULT_FRAMES:
        clip, frame = [int(x) for x in text.split(":")]
        result = place_frame_in_ct(case, ct, clip, frame, args.stride)
        if result is None:
            print(f"clip {clip} frame {frame}: not tracked, skipped")
            continue
        folder = out / f"clip{clip:04d}_f{frame:06d}"
        folder.mkdir(exist_ok=True)
        save_numbers(result, ct, folder)
        figures.overlay(result, folder / "overlay.png")
        figures.slices(result, ct, folder / "slices.png")
        figures.scene3d(result, body, camera_path, folder / "scene3d.png")


@dataclass
class FrameInCT:
    """One frame placed in the CT. The grids have one entry per sampled pixel: (rows, columns)."""
    clip: int
    frame: int
    poses: FramePoses
    image: np.ndarray       # (rows, columns, 3) colours of the sampled pixels
    in_image: np.ndarray    # (rows, columns) True inside the round endoscope image
    hits: np.ndarray        # (rows, columns, 3) CT point each pixel sees, NaN if none
    depth_mm: np.ndarray    # (rows, columns) distance of that point in front of the camera
    facing: np.ndarray      # (rows, columns) 1 = surface faces the camera, 0 = seen edge-on
    cone: np.ndarray        # (8, 3) CT points seen at the edge of the image
    centre: np.ndarray      # (3,) CT point seen at the middle of the image
    camera: np.ndarray      # (3,) camera position in the CT


def place_frame_in_ct(case, ct, clip, frame, stride):
    # 1. The four poses at this moment.
    poses = case.poses(clip, frame)
    if poses is None:
        return None

    # 2. + 3. A grid of pixels inside the round image, each cast into the CT.
    height, width = case.camera.mask.shape
    u, v = np.meshgrid(np.arange(0, width, stride), np.arange(0, height, stride))
    in_image = case.camera.mask[v, u] > 0
    pixels = np.column_stack([u[in_image], v[in_image]])
    hits, depth, facing = cast_rays(case.camera, ct, poses, pixels)

    # The view cone: 8 pixels around the edge of the round image, and its middle.
    cu, cv, radius = case.camera.image_circle()
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    edge = np.column_stack([cu + 0.95 * radius * np.cos(angles), cv + 0.95 * radius * np.sin(angles)])
    cone, _, _ = cast_rays(case.camera, ct, poses, edge)
    centre, _, _ = cast_rays(case.camera, ct, poses, [[cu, cv]])

    image = read_frame(case.clip_path(clip), frame)[v, u]  # colours at the sampled pixels
    return FrameInCT(clip, frame, poses, image, in_image,
                     hits=on_grid(hits, in_image), depth_mm=on_grid(depth, in_image),
                     facing=on_grid(facing, in_image), cone=cone, centre=centre[0],
                     camera=poses.camera_position_in_ct())


def cast_rays(camera, ct, poses, pixels):
    """For each pixel (N, 2): the CT point it sees (N, 3), how far in front of the camera that is
    (N,), and how directly the surface faces the camera (N,). NaN where no tissue is hit."""
    rays_in_camera = camera.pixel_to_ray(pixels)  # unit directions in the camera frame
    start = poses.camera_position_in_ct()
    # A direction in the CT = where a point 1 mm along the ray lands, minus where the camera is.
    rays_in_ct = poses.camera_to_ct(rays_in_camera) - start

    distance = ct.first_surface_along_rays(start, rays_in_ct).reshape(-1, 1)
    hits = start + distance * rays_in_ct
    depth = distance[:, 0] * rays_in_camera[:, 2]  # how far in front of the camera (its z)

    facing = np.full(len(hits), np.nan)
    hit = ~np.isnan(depth)
    normals = ct.surface_normals(hits[hit])
    facing[hit] = np.clip(-np.sum(normals * rays_in_ct[hit], axis=1), 0, 1)  # cos(angle between them)
    return hits, depth, facing


def check_camera_is_in_gas(case, ct, out):
    """Every tracked camera position should lie in the gas of the post-insufflation CT."""
    hu = ct.sample(case.camera_positions_in_ct(every=10))
    result = {"camera_positions": len(hu),
              "share_in_gas": round(float(np.mean(hu < GAS_HU)), 3),
              "median_hu_at_camera": float(np.median(hu))}
    print(result)
    (out / "camera_in_gas.json").write_text(json.dumps(result, indent=1))


def save_numbers(r, ct, folder):
    hu = float(ct.sample([r.camera])[0])
    seen = ~np.isnan(r.depth_mm)
    stats = {"clip": r.clip, "frame": r.frame,
             "camera_in_ct_mm": np.round(r.camera, 1).tolist(),
             "hu_at_camera": round(hu),
             "camera_in_gas": hu < GAS_HU,
             "share_of_image_seeing_tissue": round(float(seen.sum() / r.in_image.sum()), 3),
             "median_depth_mm": round(float(np.nanmedian(r.depth_mm)), 1),
             "middle_of_image_sees_ct_mm": np.round(r.centre, 1).tolist()}
    print(stats)
    (folder / "stats.json").write_text(json.dumps(stats, indent=1))
    np.savez_compressed(folder / "points.npz", camera_mm=r.camera, hits_mm=r.hits, depth_mm=r.depth_mm)


def on_grid(values, in_image):
    """Put per-pixel values back on the pixel grid, NaN outside the round image."""
    grid = np.full(in_image.shape + values.shape[1:], np.nan)
    grid[in_image] = values
    return grid


def read_frame(path, index):
    """One video frame as RGB (height, width, 3)."""
    video = cv2.VideoCapture(str(path))
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = video.read()
    video.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="the <case>_training folder")
    parser.add_argument("--out", help="output folder (default: outputs/porcine/<case>/unproject_to_ct/)")
    parser.add_argument("--frame", action="append", help=f"clip:frame, repeatable (default {DEFAULT_FRAMES})")
    parser.add_argument("--stride", type=int, default=4, help="cast a ray every N pixels")
    return parser.parse_args()


if __name__ == "__main__":
    main()
