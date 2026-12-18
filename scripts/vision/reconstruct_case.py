"""A whole case in the CT: every tracked frame's depth, fused into one voxel grid.

Two sources of depth:
  --source ct    the CT gives it: each pixel's ray is cast to the first tissue (data/ct.py: cast_rays),
                 as in unproject_to_ct.py. The geometry is the CT surface, coloured by the video: the
                 reference for what the camera saw.
  --source da3   Depth Anything 3 gives it, without the CT (vision/depth/mono.py). DA3 runs on chunks
                 shaped like the windows of run_depth.py (16 frames 15 apart, configs/vision/depth_mono.yaml;
                 vision/depth/windows.py: chunk_blocks), told the tracked poses, and the mm scale of each
                 chunk comes from the tracked camera motion within it. A chunk whose camera moved less than
                 min_baseline_mm (scale mostly noise) or more than max_baseline_mm (frames stop overlapping)
                 is skipped: its frames are not reconstructed. Every --compare-every-s seconds one frame's
                 DA3 depth is compared with the CT's along the same rays.
Either way the tracked poses place each frame in the CT, and every --pixel-stride-th pixel becomes a
point that adds to a voxel grid (vision/reconstruction/fusion.py). Frames whose tracked camera is not
at least 2 mm inside the insufflated cavity of the CT (pressed into the wall, or a tracking glitch)
are skipped: what they see is not the cavity wall.

The case is split over a Slurm array (--part i/N: the i-th of N equal shares of frames, in time
order). --merge then puts the parts together, draws the figures and compares the grid with the
post-insufflation CT: the signed distance of every voxel to the wall of the insufflated cavity
(evaluation/metrics.py), and for DA3 how much of the CT reconstruction it covers (run --source ct first):
    CASE_DIR=... sbatch cluster/slurm/reconstruct_case_ct.sbatch
    CASE_DIR=... sbatch cluster/slurm/reconstruct_case_da3.sbatch
Results: outputs/porcine/<case>/reconstruct_case/{ct, da3}/
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import yaml

from insufflation.data.cases import AtlasCase
from insufflation.data.video import read_frames
from insufflation.evaluation.metrics import percentiles
from insufflation.paths import CONFIG_DIR, output_root
from insufflation.vision.depth.windows import chunk_blocks, tracked_video_frames
from insufflation.vision.reconstruction.fusion import VoxelGrid

# A frame counts only if its tracked camera is at least this far inside the cavity's gas. A camera on
# or in the wall (pressed into it, or a tracking glitch) sees tissue first, not the cavity wall.
MIN_CAMERA_IN_GAS_MM = 2.0


def main():
    args = parse_args()
    resolve_settings(args)
    case = AtlasCase(args.case)
    root = Path(args.out) if args.out else output_root() / "porcine" / case.folder.name / "reconstruct_case"
    out = root / args.source
    (out / "parts").mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(case, args, out, root)
    else:
        run_part(case, args, out)


# --- one part ---------------------------------------------------------------------------------

def run_part(case, args, out):
    part, parts = [int(x) for x in args.part.split("/")]
    work = plan_work(case, args)
    mine = [w for w, p in zip(work, share_out(work, parts)) if p == part]
    n_frames = sum(len(w["frames"]) for w in mine)
    print(f"part {part}/{parts}: {len(mine)} blocks, {n_frames} frames "
          f"(case: {sum(len(w['frames']) for w in work)} frames, {len(work)} blocks)", flush=True)

    from insufflation.data.ct import CTVolume, cast_rays
    from insufflation.evaluation.metrics import CavitySurface
    ct = CTVolume(case.ct_path)
    cameras = [case.camera_to_ct_matrices(w["rows"])[:, :3, 3] for w in mine]
    cavity = CavitySurface(ct, np.empty((0, 3)), np.vstack(cameras)) if mine else None
    model = None
    if args.source == "da3":
        from insufflation.vision.depth.mono import DepthAnything3
        model = DepthAnything3(args.checkpoint, device=args.device, process_res=args.process_res)

    grid = VoxelGrid(args.voxel_mm)
    pixels = sample_pixels(case.camera.mask, args.pixel_stride)  # CT source: recorded-image pixels
    compare_pixels = sample_pixels(case.camera.mask, args.compare_stride)
    chunks, comparisons, outside = [], [], 0
    next_compare = -np.inf
    start, done, last_print = time.time(), 0, time.time()
    for w in mine:
        images = read_frames(case.clip_path(w["clip"]), w["frames"])
        at = {int(f): n for n, f in enumerate(w["frames"])}
        cam_to_ct = case.camera_to_ct_matrices(w["rows"])
        in_cavity = cavity.signed_distance(cam_to_ct[:, :3, 3]) < -MIN_CAMERA_IN_GAS_MM
        outside += int((~in_cavity).sum())
        if args.source == "ct":
            for n in np.flatnonzero(in_cavity):
                hits, _, _ = cast_rays(case.camera, ct, MatrixPose(cam_to_ct[n]), pixels)
                grid.add(hits, images[n][pixels[:, 1], pixels[:, 0]], w["time_s"][n])
        else:
            for chunk in w["chunks"]:
                index = np.array([at[int(f)] for f in chunk])
                index = index[in_cavity[index]]
                if not len(index):
                    chunks.append({"clip": w["clip"], "first_frame": int(chunk[0]), "last_frame": int(chunk[-1]),
                                   "frames": len(chunk), "skipped_reason": "camera outside the cavity"})
                    continue
                chunk = w["frames"][index]
                info = {"clip": w["clip"], "first_frame": int(chunk[0]), "last_frame": int(chunk[-1]),
                        "frames": len(chunk), "time_s": round(float(w["time_s"][index].mean()), 2),
                        "baseline_mm": round(baseline_of(cam_to_ct[index]), 2)}
                result, reason = run_chunk(model, case, images[index], cam_to_ct[index], args)
                chunks.append(info)
                if result is None:
                    info["skipped_reason"] = reason
                    continue
                info["da3_unit_per_mm"] = result.scale
                info["path_error_mm"] = round(float(np.nanmedian(result.path_error_mm)), 3)
                for k, n in enumerate(index):
                    add_depth_map(grid, result, k, cam_to_ct[n], w["time_s"][n], args.pixel_stride)
                middle = len(index) // 2
                if args.compare_every_s > 0 and w["time_s"][index[middle]] >= next_compare:
                    next_compare = w["time_s"][index[middle]] + args.compare_every_s
                    comparisons.append({**compare_with_ct(case, ct, result, middle, cam_to_ct[index[middle]],
                                                          compare_pixels),
                                        "clip": w["clip"], "frame": int(chunk[middle]),
                                        "time_s": round(float(w["time_s"][index[middle]]), 2)})
        done += len(w["frames"])
        if time.time() - last_print > 60 or done == n_frames:
            rate = done / (time.time() - start)
            print(f"{done}/{n_frames} frames, {rate:.1f} frames/s, about "
                  f"{(n_frames - done) / max(rate, 1e-9) / 60:.0f} min left, {len(grid)} voxels", flush=True)
            last_print = time.time()

    grid.save(out / "parts" / f"part_{part:03d}.npz")
    (out / "parts" / f"part_{part:03d}.json").write_text(json.dumps({
        "part": part, "parts": parts, "frames": n_frames, "frames_camera_outside_cavity": outside,
        "blocks": len(mine), "seconds": round(time.time() - start),
        "settings": settings(args), "chunks": chunks, "compared_with_ct": comparisons}, indent=1))
    print(f"part {part} done: {len(grid)} voxels, {time.time() - start:.0f} s", flush=True)


def plan_work(case, args):
    """All tracked frames of the case (or of --clips), as blocks in time order: dicts with clip,
    frames, tracking rows, case time per frame, and the DA3 chunks of the block."""
    starts = clip_start_times(case)
    work = []
    for clip in chosen_clips(case, args):
        row_of_frame = tracked_video_frames(case, clip)
        frames = np.array(sorted(row_of_frame), dtype=int)
        for block in chunk_blocks(frames, args.chunk, args.spacing, args.min_chunk):
            block_frames = np.sort(np.concatenate(block))
            work.append({"clip": clip, "frames": block_frames, "chunks": block,
                         "rows": np.array([row_of_frame[int(f)] for f in block_frames]),
                         "time_s": starts[clip] + block_frames / starts["fps"]})
    return work


def chosen_clips(case, args):
    return [int(c) for c in args.clips.split(",")] if args.clips else sorted(np.unique(case.clip_id).tolist())


def share_out(work, parts):
    """Which part each block goes to: parts get equal shares of frames, each a stretch of time."""
    sizes = np.array([len(w["frames"]) for w in work], float)
    before = np.cumsum(sizes) - sizes
    return np.minimum((before / sizes.sum() * parts).astype(int), parts - 1)


def clip_start_times(case):
    """{clip: start of the clip on the case's time axis (s)}, plus "fps"."""
    with h5py.File(case.h5_path, "r") as h5:
        clips = json.loads(h5.attrs["clips"])
    starts = {int(c["clip"]): float(c["case_start_s"]) for c in clips}
    starts["fps"] = float(clips[0]["fps"])
    return starts


def sample_pixels(mask, stride):
    """Every stride-th pixel inside the round image: (N, 2) as (u, v)."""
    v, u = np.mgrid[0:mask.shape[0]:stride, 0:mask.shape[1]:stride]
    inside = mask[v, u] > 0
    return np.column_stack([u[inside], v[inside]])


class MatrixPose:
    """A camera -> CT pose from one 4x4 matrix, with the two methods cast_rays needs."""

    def __init__(self, matrix):
        self.R, self.t = matrix[:3, :3], matrix[:3, 3]

    def camera_to_ct(self, points):
        return np.asarray(points, float) @ self.R.T + self.t

    def camera_position_in_ct(self):
        return self.t.copy()


def baseline_of(cam_to_ct):
    """Size of the box around the camera positions (its diagonal, mm), as in windows.py."""
    return float(np.linalg.norm(np.ptp(cam_to_ct[:, :3, 3], axis=0)))


def run_chunk(model, case, images, cam_to_ct, args):
    """DA3 on one chunk, scaled by the tracked camera motion. Returns (result, None), or
    (None, why it was skipped) when the camera motion cannot give a trustworthy scale."""
    baseline = baseline_of(cam_to_ct)
    if len(images) < 3:
        return None, "fewer than 3 frames"
    if baseline < args.min_baseline_mm:
        return None, "camera moved too little"
    if baseline > args.max_baseline_mm:
        return None, "camera moved too far"
    try:
        return model.predict(images, case.camera, cam_to_ct), None
    except Exception as error:  # e.g. a degenerate fit of the two camera paths
        print(f"chunk skipped: {type(error).__name__}: {error}", flush=True)
        return None, f"DA3 failed: {type(error).__name__}"


def add_depth_map(grid, result, k, cam_to_ct, time_s, stride):
    """Frame k of a DA3 result into the grid: every stride-th pixel of its (undistorted) depth map."""
    from insufflation.geometry.depth import depth_map_to_points

    pixels, in_camera = depth_map_to_points(result.depth_mm[k], result.camera.K, stride=stride)
    u, v = pixels[:, 0].astype(int), pixels[:, 1].astype(int)
    points = in_camera @ cam_to_ct[:3, :3].T + cam_to_ct[:3, 3]
    grid.add(points, result.images[k][v, u], time_s)


def compare_with_ct(case, ct, result, k, cam_to_ct, pixels):
    """DA3's depth of frame k vs the CT's along the same rays (pixels of the recorded image)."""
    from insufflation.data.ct import cast_rays
    from insufflation.geometry.depth import depth_along_rays
    from insufflation.vision.depth.scale import compare_depths, scale_to

    _, ct_depth, _ = cast_rays(case.camera, ct, MatrixPose(cam_to_ct), pixels)
    da3_depth = depth_along_rays(result.depth_mm[k], result.camera.K, case.camera.pixel_to_ray(pixels))
    stats = compare_depths(da3_depth, ct_depth)
    if stats["pixels_compared"]:
        stats["oracle_scale_from_ct"] = round(scale_to(da3_depth, ct_depth), 3)
    return stats


# --- merge ------------------------------------------------------------------------------------

def merge(case, args, out, root):
    infos = [json.loads(p.read_text()) for p in sorted((out / "parts").glob("part_*.json"))]
    if not infos:
        raise SystemExit(f"no parts in {out / 'parts'}")
    expected = infos[0]["parts"]
    missing = sorted(set(range(expected)) - {i["part"] for i in infos})
    if missing:
        print(f"WARNING: parts {missing} of {expected} are missing: merging the {len(infos)} there are")

    grid = VoxelGrid.load(out / "parts" / f"part_{infos[0]['part']:03d}.npz")
    for info in infos[1:]:
        grid.merge(VoxelGrid.load(out / "parts" / f"part_{info['part']:03d}.npz"))
    grid.save(out / "fused.npz")
    grid.to_ply(out / "fused.ply")
    print(f"{len(grid)} voxels", flush=True)

    chunks = [c for i in infos for c in i["chunks"]]
    comparisons = [c for i in infos for c in i["compared_with_ct"]]
    stats = {"case": case.folder.name, "variant": out.name, "settings": infos[0]["settings"],
             "parts": len(infos), "parts_missing": missing,
             "frames": sum(i["frames"] for i in infos),
             "frames_camera_outside_cavity": sum(i.get("frames_camera_outside_cavity", 0) for i in infos),
             "compute_hours": round(sum(i["seconds"] for i in infos) / 3600, 2),
             "voxels": len(grid), "voxel_mm": grid.voxel_mm,
             "voxels_seen_in_frames": {f">={n}": int((grid.frames >= n).sum()) for n in (1, 2, 5, 20, 100)},
             "frames_per_voxel": percentiles(grid.frames)}
    if chunks:
        used = [c for c in chunks if "skipped_reason" not in c]
        stats["chunks"] = {
            "count": len(chunks), "used": len(used),
            "share_of_frames_covered": round(sum(c["frames"] for c in used) / max(sum(c["frames"] for c in chunks), 1), 3),
            "skipped": dict(Counter(c["skipped_reason"] for c in chunks if "skipped_reason" in c)),
            "baseline_mm": percentiles([c.get("baseline_mm") for c in chunks]),
            "baseline_mm_where_used": percentiles([c["baseline_mm"] for c in used]),
            "path_error_mm_where_used": percentiles([c["path_error_mm"] for c in used])}
    if comparisons:
        stats["compared_with_ct"] = summarise(comparisons)
        (out / "compared_with_ct.json").write_text(json.dumps(comparisons, indent=1))

    from insufflation.viz import video_ct as figures
    points, colours = grid.points(), grid.colours()
    figures.orthographic_views(points, colours, grid.voxel_mm, f"{case.folder.name}: {out.name}, "
                               f"{stats['frames']} frames, {len(grid)} voxels of {grid.voxel_mm:g} mm",
                               out / "views.png")
    stats["compared_with_ct_surface"] = compare_with_ct_surface(case, args, points, grid.frames,
                                                                grid.voxel_mm, comparisons, out)

    ct_grid_path = root / "ct" / "fused.npz"
    if out.name != "ct" and ct_grid_path.exists():
        stats["vs_ct_reconstruction"] = compare_with_ct_grid(points, ct_grid_path)
    elif out.name != "ct":
        print(f"no {ct_grid_path}: run --source ct (and its merge) first for the coverage numbers")
    print(json.dumps(stats, indent=1))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


def compare_with_ct_surface(case, args, points, frames, voxel_mm, comparisons, out):
    """Signed distance of every voxel to the wall of the insufflated cavity in the CT: < 0 in the
    gas (too shallow), > 0 in tissue (too deep). For --source ct this is ~0 by construction."""
    from insufflation.data.ct import CTVolume
    from insufflation.evaluation.metrics import CavitySurface, surface_distance_stats
    from insufflation.viz import video_ct as figures

    cameras = case.camera_positions_in_ct(every=10)
    if args.clips:
        rows = np.flatnonzero(case.tracked)[::10]
        cameras = cameras[np.isin(case.clip_id[rows], chosen_clips(case, args))]
    surface = CavitySurface(CTVolume(case.ct_path), points, cameras)
    signed = surface.signed_distance(points)
    result = {"share_of_cameras_in_cavity": surface.share_of_cameras_in_cavity,
              "all_voxels": surface_distance_stats(signed),
              "voxels_seen_in_5+_frames": surface_distance_stats(signed[frames >= 5])}
    np.savez_compressed(out / "surface_distance.npz", points_mm=points.astype(np.float32),
                        signed_mm=signed.astype(np.float32), frames=frames)
    median = result["all_voxels"].get("signed_mm", {}).get("median", float("nan"))
    figures.signed_distance_views(points, signed, voxel_mm, f"{case.folder.name}: {out.name} vs the CT surface "
                                  f"(median {median:+.1f} mm)", out / "vs_ct.png", comparisons=comparisons)
    return result


def compare_with_ct_grid(points, ct_grid_path):
    """How the DA3 reconstruction relates to the CT reconstruction (the CT surface the camera saw)."""
    from scipy.spatial import cKDTree

    ct_points = VoxelGrid.load(ct_grid_path).points()
    distance, _ = cKDTree(ct_points).query(points, workers=-1)
    reached, _ = cKDTree(points).query(ct_points, distance_upper_bound=3.0, workers=-1)
    return {"ct_reconstruction_voxels": len(ct_points),
            "distance_to_ct_reconstruction_mm": percentiles(distance),
            "share_of_ct_reconstruction_covered_within_3mm": round(float(np.isfinite(reached).mean()), 3)}


def summarise(comparisons):
    good = [c for c in comparisons if c.get("pixels_compared")]
    if not good:
        return {"frames": 0}
    return {"frames": len(good),
            "median_ratio": percentiles([c["median_ratio"] for c in good]),
            "abs_rel": percentiles([c["abs_rel"] for c in good]),
            "abs_rel_after_scaling": percentiles([c["abs_rel_after_scaling"] for c in good]),
            "share_ratio_within_10pct": round(float(np.mean([abs(c["median_ratio"] - 1) < 0.1 for c in good])), 3)}


def settings(args):
    keys = ["source", "clips", "pixel_stride", "voxel_mm", "compare_every_s", "compare_stride"]
    if args.source == "da3":
        keys += ["chunk", "spacing", "min_chunk", "min_baseline_mm", "max_baseline_mm", "checkpoint", "process_res"]
    return {k: getattr(args, k) for k in keys}


def resolve_settings(args):
    """DA3 chunks default to the windows of configs/vision/depth_mono.yaml (as run_depth.py)."""
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key, cfg_key in (("chunk", "views"), ("spacing", "step"), ("min_baseline_mm", "min_baseline_mm"),
                         ("max_baseline_mm", "max_baseline_mm"), ("checkpoint", "checkpoint"),
                         ("process_res", "process_res")):
        if getattr(args, key) is None:
            setattr(args, key, cfg[cfg_key])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="the <case>_training folder")
    parser.add_argument("--source", choices=["ct", "da3"], required=True, help="where the depth comes from")
    parser.add_argument("--part", default="0/1", help="i/N: the i-th of N shares of the case (Slurm array)")
    parser.add_argument("--merge", action="store_true", help="put the parts together and compare")
    parser.add_argument("--clips", help="only these clips, comma-separated (default: all)")
    parser.add_argument("--pixel-stride", type=int, default=16, help="every n-th pixel becomes a point")
    parser.add_argument("--voxel-mm", type=float, default=1.0)
    parser.add_argument("--config", default=CONFIG_DIR / "vision" / "depth_mono.yaml",
                        help="DA3 settings; the chunk options below default to its windows")
    parser.add_argument("--chunk", type=int, help="DA3: frames per chunk (default: views)")
    parser.add_argument("--spacing", type=int, help="DA3: frames between the frames of a chunk (default: step)")
    parser.add_argument("--min-chunk", type=int, default=4, help="DA3: smallest chunk worth its own run")
    parser.add_argument("--min-baseline-mm", type=float, help="DA3: skip chunks whose camera moved less")
    parser.add_argument("--max-baseline-mm", type=float, help="DA3: skip chunks whose camera moved more")
    parser.add_argument("--compare-every-s", type=float, default=10.0,
                        help="DA3: compare one frame with the CT every n s of video (0: never)")
    parser.add_argument("--compare-stride", type=int, default=8, help="DA3: CT ray every n-th pixel there")
    parser.add_argument("--checkpoint")
    parser.add_argument("--process-res", type=int)
    parser.add_argument("--device")
    parser.add_argument("--out", help="default: outputs/porcine/<case>/reconstruct_case/")
    return parser.parse_args()


if __name__ == "__main__":
    main()
