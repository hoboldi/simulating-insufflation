"""One wall from many DA3 chunks: save DA3's depth maps, align the chunks to each other, fuse them.

reconstruct_case.py --source da3 puts every chunk where the tracking says, so a wall seen by ten chunks
appears ten times, a few mm apart. Here the chunks are made to agree before they are fused:

  depth   DA3 on chunks of a few clips (GPU), depth maps saved to <out>/chunks/ (every 8th pixel)
  fuse    small pose corrections per chunk so that overlapping walls coincide
          (vision/reconstruction/align.py), then one surface (vision/reconstruction/tsdf.py)

This is the standard DA3 pipeline. Use clips between which the anatomy did not change: moved bowel is not
one wall. The default, 0-12, was chosen on case 10; choose --clips anew for other cases. The CT is not used
to build the surface, only to skip frames whose camera lies outside its cavity (as reconstruct_case.py;
--keep-all-frames turns that off) and to check the result.

Results: outputs/porcine/<case>/reconstruct_case/da3_aligned/<name>/: fused.ply, stats.json, views.png,
vs_ct.png, corrections.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from insufflation.data.cases import AtlasCase
from insufflation.data.video import read_frames
from insufflation.paths import CONFIG_DIR, output_root
from reconstruct_case import MIN_CAMERA_IN_GAS_MM, baseline_of, plan_work, resolve_settings, share_out

SAVE_STRIDE = 8  # every n-th pixel of the depth maps is kept: ~0.5 mm on tissue 75 mm away
FIT_FRAMES, HELD_OUT_FRAMES = [1, 4, 7, 10, 13], [5, 11]  # of a chunk: to solve with, to score with


def main():
    args = parse_args()
    resolve_settings(args)
    args.clips = expand_clips(args.clips)
    case = AtlasCase(args.case)
    out = Path(args.out) if args.out else output_root() / "porcine" / case.folder.name / "reconstruct_case" / "da3_aligned"
    (out / args.chunks_dir).mkdir(parents=True, exist_ok=True)
    if args.stage == "depth":
        save_depth(case, args, out / args.chunks_dir)
    else:
        align_and_fuse(case, args, out / args.chunks_dir, out / args.name)


def save_depth(case, args, folder):
    """DA3 on --phases of the interleaved chunks of every block; one file per chunk."""
    from insufflation.vision.depth.mono import DepthAnything3

    work = [w for w in plan_work(case, args) if any(usable(case, args, w, c) for c in chosen_chunks(w, args.phases))]
    part, parts = [int(x) for x in args.part.split("/")]
    mine = [w for w, p in zip(work, share_out(work, parts)) if p == part]
    model = DepthAnything3(args.checkpoint, device=args.device, process_res=args.process_res)
    start, saved = time.time(), 0
    for number, w in enumerate(mine):
        chunks = [c for c in chosen_chunks(w, args.phases) if usable(case, args, w, c)]
        wanted = np.unique(np.concatenate(chunks))
        images = read_frames(case.clip_path(w["clip"]), wanted)
        for frames in chunks:
            index = np.searchsorted(w["frames"], frames)
            rows = w["rows"][index]
            cam_to_ct = case.camera_to_ct_matrices(rows)
            try:
                result = model.predict(images[np.searchsorted(wanted, frames)], case.camera, cam_to_ct)
            except Exception as error:  # e.g. a degenerate fit of the two camera paths
                print(f"chunk skipped: {type(error).__name__}: {error}", flush=True)
                continue
            K = result.camera.K.copy()
            K[:2] /= SAVE_STRIDE
            np.savez_compressed(
                folder / f"clip{w['clip']:04d}_f{frames[0]:06d}.npz", clip=w["clip"], frames=frames, rows=rows,
                time_s=w["time_s"][index], K=K, cam_to_ct=cam_to_ct, da3_unit_per_mm=result.scale,
                baseline_mm=result.baseline_mm,
                depth_mm=result.depth_mm[:, ::SAVE_STRIDE, ::SAVE_STRIDE].astype(np.float16),
                images=result.images[:, ::SAVE_STRIDE, ::SAVE_STRIDE])
            saved += 1
        print(f"{number + 1}/{len(mine)} blocks, {saved} chunks, {time.time() - start:.0f} s", flush=True)


def align_and_fuse(case, args, chunks_folder, out):
    import torch

    from insufflation.data.ct import CTVolume
    from insufflation.evaluation.metrics import CavitySurface, percentiles, surface_distance_stats
    from insufflation.vision.reconstruction import align, tsdf
    from insufflation.viz import video_ct as figures

    start = time.time()
    say = lambda text: print(f"[{time.time() - start:3.0f} s] {text}", flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    clips = [int(c) for c in args.clips.split(",")] if args.clips else None
    files = [f for f in sorted(chunks_folder.glob("clip*.npz")) if clips is None or int(f.name[4:8]) in clips]
    if not files:
        raise SystemExit(f"no chunks of clips {args.clips} in {chunks_folder}: run the depth stage first")
    sets = {name: load_chunks(case, files, pick, device) for name, pick in
            (("fit", FIT_FRAMES), ("held_out", HELD_OUT_FRAMES), ("all", range(0, 20, args.fuse_every)))}

    data, _ = sets["all"]
    cameras = data.history[:, data.history.shape[1] // 2, :3, 3].cpu().numpy()
    low, high = np.percentile(cameras, [1, 99], axis=0)
    cavity = CavitySurface(CTVolume(case.ct_path), np.array([low - 110, high + 110]), cameras)
    say(f"{len(files)} chunks and the CT loaded")
    skipped = 0
    for name, (data, info) in sets.items():
        inside = cavity.signed_distance(data.history[:, data.history.shape[1] // 2, :3, 3].cpu().numpy()) < -MIN_CAMERA_IN_GAS_MM
        if not args.keep_all_frames:
            skipped = int((~inside).sum()) if name == "all" else skipped
            keep = np.flatnonzero(inside)
            sets[name] = (data.subset(torch.tensor(keep, device=device)), {k: v[keep] for k, v in info.items()})

    # --- align, scored on frames the solver does not see ---
    (fit, _), (held_out, held_info), (data, info) = sets["fit"], sets["held_out"], sets["all"]
    none = align.Correction.zero(fit)
    correction = none
    if not args.no_align:
        correction = align.solve(fit, align.overlapping_pairs(fit), shared=args.shared, lag=args.shared,
                                 evidence=args.evidence)
    pairs = align.overlapping_pairs(held_out, per_frame=60, seed=1)
    a, b = pairs.cpu().numpy().T
    same = held_info["clip"][a] == held_info["clip"][b]
    gaps = {}
    for when, c in (("before", none), ("after", correction)):
        offset = np.abs(align.measure_gaps(held_out, pairs, c)[0])
        gaps[when] = {"all": percentiles(offset), "same_clip": percentiles(offset[same]),
                      "different_clips": percentiles(offset[~same])}
    say(f"wall gap between chunks, median: {gaps['before']['all']['median']} -> {gaps['after']['all']['median']} mm")

    # --- fuse, compare with the CT ---
    poses, _ = align.camera_to_ct(data, correction)
    surface = tsdf.fuse(data, poses, info["image"], voxel_mm=args.voxel_mm, trunc_mm=args.trunc_mm,
                        min_frames=args.min_frames)
    say(f"{len(data.depth)} frames fused, {len(surface.points)} surface points")
    out.mkdir(parents=True, exist_ok=True)
    signed = cavity.signed_distance(surface.points)
    stats = {"case": case.folder.name, "clips": sorted(set(info["clip"].tolist())), "chunks": len(files),
             "frames_fused": len(data.depth), "frames_camera_outside_cavity": skipped,
             "settings": {k: getattr(args, k) for k in ("no_align", "shared", "evidence", "voxel_mm", "trunc_mm",
                                                        "min_frames", "fuse_every", "keep_all_frames")},
             "held_out_frame_pairs": len(pairs), "wall_gap_mm": gaps,
             "chunk_shift_mm": percentiles(correction.chunk_mm.norm(dim=1).cpu().numpy()),
             "chunk_rotation_deg": percentiles(np.degrees(correction.chunk_rot.norm(dim=1).cpu().numpy())),
             "surface_points": len(surface.points),
             "double_wall_share": tsdf.double_wall_share(surface.points, surface.normals),
             "compared_with_ct_surface": surface_distance_stats(signed)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    tsdf.to_ply(surface, out / "fused.ply")
    np.savez(out / "corrections.npz", files=[f.name for f in files],
             **{k: getattr(correction, k).cpu().numpy() for k in ("shared_rot", "shared_mm", "lag", "chunk_rot", "chunk_mm")})
    title = f"{case.folder.name}: DA3, {len(files)} chunks" + (" as tracked" if args.no_align else " aligned")
    figures.orthographic_views(surface.points, surface.colours, args.voxel_mm, title, out / "views.png")
    figures.signed_distance_views(surface.points, signed, args.voxel_mm, title + " vs the CT surface", out / "vs_ct.png")
    say(json.dumps({k: stats[k] for k in ("surface_points", "double_wall_share", "chunk_shift_mm", "compared_with_ct_surface")}))


def load_chunks(case, files, pick, device, reach=12):
    """Saved chunks -> (PosedDepth, info): frames number ``pick`` of each chunk (those it has).
    info: clip, time_s, frame, colour image per loaded frame; chunk numbers follow ``files``."""
    import torch

    from insufflation.vision.reconstruction.align import PosedDepth

    depth, rows, chunk, info = [], [], [], {"clip": [], "time_s": [], "frame": [], "image": []}
    for number, file in enumerate(files):
        with np.load(file) as f:
            index = np.array([i for i in pick if i < len(f["rows"])], dtype=int)
            depth.append(f["depth_mm"][index])
            rows.append(f["rows"][index])
            chunk.append(np.full(len(index), number))
            info["clip"].append(np.full(len(index), int(f["clip"])))
            info["time_s"].append(f["time_s"][index])
            info["frame"].append(f["frames"][index])
            info["image"].append(f["images"][index])
            K = f["K"]
    info = {k: np.concatenate(v) for k, v in info.items()}
    data = PosedDepth(depth=torch.tensor(np.concatenate(depth).astype(np.float32), device=device),
                      K=torch.tensor(K, dtype=torch.float64, device=device),
                      history=torch.tensor(pose_history(case, np.concatenate(rows), reach), device=device),
                      chunk=torch.tensor(np.concatenate(chunk), device=device))
    return data, info


def pose_history(case, rows, reach):
    """Tracked camera -> CT poses (F, 2 reach + 1, 4, 4) from reach tracking samples before each row to
    reach after it. Where the clip ends or tracking drops out, the last good sample is repeated."""
    out = np.zeros((len(rows), 2 * reach + 1), dtype=int)
    out[:, reach] = rows
    for direction in (-1, 1):
        for k in range(1, reach + 1):
            before = out[:, reach + direction * (k - 1)]
            here = np.clip(before + direction, 0, len(case.tracked) - 1)
            good = case.tracked[here] & (case.clip_id[here] == case.clip_id[rows])
            out[:, reach + direction * k] = np.where(good, here, before)
    return case.camera_to_ct_matrices(out.ravel()).reshape(*out.shape, 4, 4)


def chosen_chunks(w, phases):
    """A block's chunks are shifted by one frame each, so nearly the same: a few, evenly spread, do."""
    step = max(1, len(w["chunks"]) // phases)
    return w["chunks"][::step][:phases]


def usable(case, args, w, frames):
    """Enough camera motion for a scale, not so much that the frames stop overlapping."""
    if len(frames) < 3:
        return False
    rows = w["rows"][np.searchsorted(w["frames"], frames)]
    return args.min_baseline_mm <= baseline_of(case.camera_to_ct_matrices(rows)) <= args.max_baseline_mm


def expand_clips(clips):
    """"0-3,7" -> "0,1,2,3,7"; "all" -> None."""
    if clips == "all":
        return None
    numbers = []
    for item in clips.split(","):
        first, _, last = item.partition("-")
        numbers += range(int(first), int(last or first) + 1)
    return ",".join(map(str, numbers))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["depth", "fuse"])
    parser.add_argument("--case", required=True, help="the <case>_training folder")
    parser.add_argument("--clips", default="0-12", help="e.g. 0-12, 1,4,7 or all (default: 0-12, chosen on "
                        "case 10: the anatomy had not changed yet)")
    parser.add_argument("--part", default="0/1", help="i/N: the i-th of N shares of the work")
    parser.add_argument("--phases", type=int, default=3, help="how many of a block's 15 shifted chunks to use")
    parser.add_argument("--config", default=CONFIG_DIR / "vision" / "depth_mono.yaml")
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--spacing", type=int)
    parser.add_argument("--min-chunk", type=int, default=4)
    parser.add_argument("--min-baseline-mm", type=float)
    parser.add_argument("--max-baseline-mm", type=float)
    parser.add_argument("--checkpoint")
    parser.add_argument("--process-res", type=int)
    parser.add_argument("--device")
    parser.add_argument("--chunks-dir", default="chunks")
    parser.add_argument("--name", default="fused", help="fuse: results folder")
    parser.add_argument("--no-align", action="store_true", help="fuse: leave the chunks where the tracking puts them")
    parser.add_argument("--shared", action="store_true", help="fuse: also solve one hand-eye + time offset for all")
    parser.add_argument("--evidence", type=float, default=30.0,
                        help="fuse: how strongly overlaps outweigh the tracked poses (align.py: solve)")
    parser.add_argument("--voxel-mm", type=float, default=2.0)
    parser.add_argument("--trunc-mm", type=float, default=8.0, help="fuse: walls closer than this become one")
    parser.add_argument("--min-frames", type=int, default=3, help="fuse: surface must be seen in this many frames")
    parser.add_argument("--fuse-every", type=int, default=2, help="fuse: every n-th frame of a chunk")
    parser.add_argument("--keep-all-frames", action="store_true")
    parser.add_argument("--out", help="default: outputs/porcine/<case>/reconstruct_case/da3_aligned/")
    return parser.parse_args()


if __name__ == "__main__":
    main()
