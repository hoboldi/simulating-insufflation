"""Depth from the laparoscope video with Depth Anything 3, scaled by the tracking, checked against the CT.

For each window of frames (vision/depth/windows.py):
  1. read the frames and their camera -> CT poses (data/video.py, data/cases.py)
  2. DA3, told the tracked poses, predicts a depth map per frame in mm (vision/depth/mono.py)
  3. every n-th pixel of every frame becomes a point in the CT (geometry/depth.py)
  4. --compare-ct, two comparisons with the post-insufflation CT:
     - depth: the middle frame's rays are cast through the CT (data/ct.py); DA3's depth and the
       CT's are compared on the same pixels (vision/depth/scale.py): is the scale right?
     - surface: every point of every frame gets its signed distance to the wall of the insufflated
       cavity (evaluation/metrics.py): < 0 in the gas (too shallow), > 0 in tissue (too deep)

Settings: configs/vision/depth_mono.yaml, each overridable here. Needs a GPU, so run it through Slurm:
    CASE_DIR=<path to the <case>_training folder> sbatch cluster/slurm/run_depth.sbatch [--frame clip:frame ...]
Results: outputs/porcine/<case>/depth_da3/<window>/ (depth.npz, points.npz, stats.json, figures),
and summary.json over the windows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from insufflation.data.cases import AtlasCase
from insufflation.data.video import read_frames
from insufflation.geometry.depth import depth_along_rays, depth_map_to_points
from insufflation.geometry.transforms import Pose
from insufflation.paths import CONFIG_DIR, output_root
from insufflation.vision.depth.mono import DepthAnything3
from insufflation.vision.depth.scale import compare_depths, scale_to
from insufflation.vision.depth.windows import find_windows, window_around

SETTINGS = ["checkpoint", "process_res", "views", "step", "windows", "min_baseline_mm", "max_baseline_mm",
            "save_stride", "points_stride", "compare_stride"]


def main():
    args = parse_args()
    cfg = load_settings(args)
    case = AtlasCase(args.case)
    out = Path(args.out) if args.out else output_root() / "porcine" / case.folder.name / "depth_da3"
    out.mkdir(parents=True, exist_ok=True)

    windows = choose_windows(case, cfg, args.frame)
    if not windows:
        raise SystemExit("no window found: try --frame, a smaller --step or --min-baseline-mm")
    model = DepthAnything3(cfg["checkpoint"], device=args.device, process_res=cfg["process_res"])
    ct = load_ct(case) if args.compare_ct else None

    summary = []
    for window in windows:
        print(f"{window.name}: {len(window.frames)} frames, camera moved {window.baseline_mm:.1f} mm")
        frames = read_frames(case.clip_path(window.clip), window.frames)
        result = model.predict(frames, case.camera, window.cam_to_ct)
        folder = out / window.name
        folder.mkdir(exist_ok=True)
        stats = describe(window, result, cfg)
        points, view = save_depth(window, result, cfg, folder)
        if ct is not None:
            stats["compared_with_ct"] = compare_with_ct(case, ct, window, result, cfg, folder)
            stats["compared_with_ct_surface"] = compare_with_surface(ct, window, points, view, folder)
        print(json.dumps(stats, indent=1))
        (folder / "stats.json").write_text(json.dumps(stats, indent=1))
        summary.append(stats)
    (out / "summary.json").write_text(json.dumps({"settings": cfg, "overall": overall(summary),
                                                  "windows": summary}, indent=1, default=str))


def choose_windows(case, cfg, frames):
    if not frames:
        return find_windows(case, cfg["views"], cfg["step"], cfg["windows"],
                            cfg["min_baseline_mm"], cfg["max_baseline_mm"])
    windows = []
    for text in frames:
        clip, frame = [int(x) for x in text.split(":")]
        window = window_around(case, clip, frame, cfg["views"], cfg["step"])
        if window is None:
            print(f"clip {clip} frame {frame}: some frames of its window are not tracked, skipped")
        else:
            windows.append(window)
    return windows


def describe(window, result, cfg):
    error = result.path_error_mm
    return {"clip": window.clip, "frames": window.frames.tolist(), "checkpoint": cfg["checkpoint"],
            "camera_moved_mm": round(window.baseline_mm, 1),
            "da3_unit_per_mm": result.scale,
            "camera_path_error_mm": {"median": round(float(np.nanmedian(error)), 2),
                                     "max": round(float(np.nanmax(error)), 2)} if np.isfinite(error).any() else None,
            "median_depth_mm": round(float(np.nanmedian(result.depth_mm)), 1)}


def save_depth(window, result, cfg, folder):
    """depth.npz: depth maps (every save_stride-th pixel of the undistorted frame);
    points.npz: every points_stride-th pixel of every frame as a point in the CT, with its colour.
    Returns those points (N, 3) and the frame each comes from (N,)."""
    s = cfg["save_stride"]
    np.savez_compressed(folder / "depth.npz",
                        depth_mm=result.depth_mm[:, ::s, ::s].astype(np.float16),
                        confidence=result.confidence[:, ::s, ::s].astype(np.float16),
                        pixel_stride=s, K=result.camera.K, cam_to_ct=window.cam_to_ct,
                        da3_cam_to_ct=result.da3_cam_to_ct if result.da3_cam_to_ct is not None else np.nan,
                        clip=window.clip, frames=window.frames)
    points, colours, confidence, view = [], [], [], []
    for n, depth in enumerate(result.depth_mm):
        pixels, in_camera = depth_map_to_points(depth, result.camera.K, stride=cfg["points_stride"])
        u, v = pixels[:, 0].astype(int), pixels[:, 1].astype(int)
        points.append(Pose.from_matrix(window.cam_to_ct[n]).apply(in_camera))
        colours.append(result.images[n][v, u])
        confidence.append(result.confidence[n][v, u])
        view.append(np.full(len(u), n))
    points, view = np.vstack(points), np.concatenate(view)
    np.savez_compressed(folder / "points.npz", points_mm=points.astype(np.float32),
                        colours=np.vstack(colours), confidence=np.concatenate(confidence).astype(np.float16),
                        view=view.astype(np.int16))
    return points, view


def compare_with_ct(case, ct, window, result, cfg, folder):
    """The middle frame: DA3 depth vs the depth of the first tissue along the same rays in the CT."""
    from insufflation.data.ct import cast_rays
    from insufflation.viz import video_ct as figures

    n = window.centre
    poses = case.poses_at_row(window.rows[n])
    stride = cfg["compare_stride"]
    height, width = case.camera.mask.shape
    u, v = np.meshgrid(np.arange(0, width, stride), np.arange(0, height, stride))
    in_image = case.camera.mask[v, u] > 0
    pixels = np.column_stack([u[in_image], v[in_image]])  # pixels of the recorded (distorted) frame

    hits, ct_depth, _ = cast_rays(case.camera, ct, poses, pixels)
    rays = case.camera.pixel_to_ray(pixels)
    da3_depth = depth_along_rays(result.depth_mm[n], result.camera.K, rays)
    stats = compare_depths(da3_depth, ct_depth)
    stats["oracle_scale_from_ct"] = round(scale_to(da3_depth, ct_depth), 3)

    def on_grid(values):
        grid = np.full(in_image.shape, np.nan)
        grid[in_image] = values
        return grid

    frame = read_frames(case.clip_path(window.clip), [window.frames[n]])[0]
    title = (f"{window.name}: camera moved {window.baseline_mm:.0f} mm, DA3/CT median "
             f"{stats.get('median_ratio', float('nan')):.2f}, abs rel {stats.get('abs_rel', float('nan')):.2f}")
    figures.depth_comparison(frame[v, u], on_grid(da3_depth), on_grid(ct_depth), title,
                             folder / "depth_vs_ct.png")
    seen = np.isfinite(da3_depth) & np.isfinite(ct_depth)
    da3_points = poses.camera_to_ct(rays[seen] * (da3_depth[seen] / rays[seen, 2])[:, None])
    figures.depth_points3d(da3_points[::3], frame[v, u][in_image][seen][::3] / 255, hits[seen][::3],
                           poses.camera_position_in_ct(), folder / "points_vs_ct.png")
    np.savez_compressed(folder / "compare_ct.npz", pixels=pixels, da3_depth_mm=da3_depth,
                        ct_depth_mm=ct_depth)
    return stats


def compare_with_surface(ct, window, points, view, folder):
    """Every DA3 point of the window vs the wall of the insufflated cavity in the CT."""
    from insufflation.evaluation.metrics import CavitySurface, surface_distance_stats
    from insufflation.viz import video_ct as figures

    surface = CavitySurface(ct, points, window.cam_to_ct[:, :3, 3])
    signed = surface.signed_distance(points)
    stats = surface_distance_stats(signed)
    stats["share_of_cameras_in_cavity"] = surface.share_of_cameras_in_cavity
    per_frame = [float(np.nanmedian(signed[view == n])) if np.isfinite(signed[view == n]).any() else None
                 for n in range(len(window.frames))]
    stats["median_signed_mm_per_frame"] = [None if m is None else round(m, 2) for m in per_frame]
    np.savez_compressed(folder / "surface_distance.npz", points_mm=points.astype(np.float32),
                        signed_mm=signed.astype(np.float32), view=view.astype(np.int16))
    title = (f"{window.name}: camera moved {window.baseline_mm:.0f} mm, DA3 points vs the CT surface: "
             f"median {stats.get('signed_mm', {}).get('median', float('nan')):+.1f} mm, "
             f"|median| {stats.get('median_abs_mm', float('nan')):.1f} mm")
    figures.signed_distance_views(points, signed, 1.0, title, folder / "surface_distance.png",
                                  per_frame=[np.nan if m is None else m for m in per_frame])
    return stats


def overall(summary):
    """Medians over the windows of the main numbers."""
    def over_windows(get):
        values = []
        for stats in summary:
            try:
                values.append(get(stats))
            except (KeyError, TypeError):
                pass
        values = [v for v in values if v is not None]
        return round(float(np.median(values)), 3) if values else None

    return {"windows": len(summary),
            "median_ratio_da3_to_ct_depth": over_windows(lambda s: s["compared_with_ct"]["median_ratio"]),
            "median_signed_mm_to_ct_surface": over_windows(
                lambda s: s["compared_with_ct_surface"]["signed_mm"]["median"]),
            "median_abs_mm_to_ct_surface": over_windows(lambda s: s["compared_with_ct_surface"]["median_abs_mm"]),
            "share_within_5mm_of_ct_surface": over_windows(
                lambda s: s["compared_with_ct_surface"]["share_within_mm"]["5"])}


def load_ct(case):
    from insufflation.data.ct import CTVolume
    return CTVolume(case.ct_path)


def load_settings(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key in SETTINGS:
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    return cfg


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="the <case>_training folder")
    parser.add_argument("--config", default=CONFIG_DIR / "vision" / "depth_mono.yaml")
    parser.add_argument("--out", help="output folder (default: outputs/porcine/<case>/depth_da3/)")
    parser.add_argument("--frame", action="append",
                        help="clip:frame, the middle of a window, repeatable (default: pick windows by camera motion)")
    parser.add_argument("--compare-ct", action=argparse.BooleanOptionalAction, default=True,
                        help="compare with the CT: depth on the middle frame, surface distance for every "
                        "frame (loads the 1.3 GB CT)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda if there is one)")
    parser.add_argument("--checkpoint")
    parser.add_argument("--process-res", type=int)
    parser.add_argument("--views", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--windows", type=int)
    parser.add_argument("--min-baseline-mm", type=float)
    parser.add_argument("--max-baseline-mm", type=float)
    parser.add_argument("--save-stride", type=int)
    parser.add_argument("--points-stride", type=int)
    parser.add_argument("--compare-stride", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    main()
