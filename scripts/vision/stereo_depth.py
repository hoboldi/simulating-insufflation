"""Test FoundationStereo on stereo pairs: disparity, metric depth, a preview and a point cloud for every pair.

Without arguments it runs on FoundationStereo's own demo pair (third_party/FoundationStereo/assets, NVIDIA's
sample, not our data), to check the setup. For a human case point it at the case's left and right
frames and its stereo calibration; the calibration formats are in docs/stereo-depth.md:

    python scripts/vision/stereo_depth.py                                              # demo pair
    python scripts/vision/stereo_depth.py --left L.png --right R.png --calib calib.yaml --name test
    python scripts/vision/stereo_depth.py --left-dir <frames>/left --right-dir <frames>/right \
        --calib <case>/stereo.yaml --name human/<case> --every 25 --max-depth-mm 300

Two checks need no ground truth, so they also work on the human cases:
  row_offset_px     after rectification a point lies on the same row in both images; measured on ORB feature
                    matches, it should be below ~1 px, otherwise the calibration or the rectification is wrong
  feature_agree_px  the left-right shift of the same feature matches is a sparse disparity; it should agree with
                    the network's dense disparity at those pixels to about a pixel

Output per pair in outputs/stereo_depth/<name>/<pair>/: preview.jpg (left | disparity | depth), depth_mm.npy,
disparity.npy, cloud.ply (mm, camera frame of the rectified left camera), stats.json. GPU only: submit with
cluster/slurm/stereo_depth.sbatch.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from insufflation.geometry.depth import unproject, write_ply
from insufflation.paths import REPO_ROOT, output_root
from insufflation.vision.depth.stereo import (FS_REPO, FoundationStereoModel, disparity_to_depth,
                                              load_calibration)

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    cfg = yaml.safe_load((REPO_ROOT / "configs/vision/depth_stereo.yaml").read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", type=Path, help="left image of one pair")
    ap.add_argument("--right", type=Path, help="right image of one pair")
    ap.add_argument("--left-dir", type=Path, help="folder of left images; pairs are matched by file name")
    ap.add_argument("--right-dir", type=Path, help="folder of right images")
    ap.add_argument("--calib", type=Path, help="calibration file (.txt FoundationStereo format, .yaml, .json)")
    ap.add_argument("--name", default="demo", help="output subfolder, e.g. human/<case>")
    ap.add_argument("--every", type=int, default=1, help="with --left-dir: use every n-th pair")
    ap.add_argument("--max-pairs", type=int, default=None, help="with --left-dir: stop after this many pairs")
    ap.add_argument("--scale", type=float, default=cfg["scale"], help="shrink the rectified images by this factor (<= 1)")
    ap.add_argument("--hierarchical", choices=["auto", "on", "off"], default=cfg["hierarchical"],
                    help="coarse-to-fine inference; auto = on above 1000 px width")
    ap.add_argument("--valid-iters", type=int, default=cfg["valid_iters"], help="refinement steps (32 default, 16 faster)")
    ap.add_argument("--max-depth-mm", type=float, default=cfg["max_depth_mm"],
                    help="drop farther points from the cloud and the depth colours (e.g. 300 for laparoscopy)")
    ap.add_argument("--ckpt", type=Path, default=cfg["checkpoint"], help="weights (.pth); see third_party/README.md")
    args = ap.parse_args()

    pairs = list_pairs(args)
    calib = load_calibration(args.calib or FS_REPO / "assets" / "K.txt")
    out = output_root() / "stereo_depth" / args.name
    print(f"{len(pairs)} pair(s) -> {out}")

    t0 = time.time()
    model = None
    summary = []
    for left_path, right_path in pairs:
        left, right = read_rgb(left_path), read_rgb(right_path)
        left, right, K, baseline_mm = calib.rectify(left, right)
        if args.scale != 1:
            left, right = (cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                           for img in (left, right))
            K = K.copy()
            K[:2] *= args.scale
        if model is None:  # build it once we know the image size (hierarchical=auto depends on it)
            hier = args.hierarchical == "on" or (args.hierarchical == "auto" and left.shape[1] > 1000)
            model = FoundationStereoModel(args.ckpt, valid_iters=args.valid_iters, hierarchical=hier)
            print(f"model {model.checkpoint} loaded in {time.time() - t0:.0f} s, hierarchical={hier}")

        t = time.time()
        disparity = model.disparity(left, right)
        seconds = time.time() - t
        depth = disparity_to_depth(disparity, K[0, 0], baseline_mm)

        folder = out / left_path.stem
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "disparity.npy", disparity.astype(np.float32))
        np.save(folder / "depth_mm.npy", depth)
        near = np.isfinite(depth) & (depth <= (args.max_depth_mm or np.inf))
        write_ply(folder / "cloud.ply", unproject(depth, K)[near], left[near])
        cv2.imwrite(str(folder / "preview.jpg"), preview(left, disparity, depth, args.max_depth_mm))

        stats = {"pair": left_path.stem, "left": str(left_path), "right": str(right_path),
                 "size_wh": [left.shape[1], left.shape[0]], "fx_px": float(K[0, 0]), "baseline_mm": baseline_mm,
                 "seconds": round(seconds, 2), "valid_fraction": round(float(np.isfinite(depth).mean()), 4),
                 "disparity_px_p1_p50_p99": percentiles(disparity), "depth_mm_p1_p50_p99": percentiles(depth),
                 **feature_check(left, right, disparity)}
        (folder / "stats.json").write_text(json.dumps(stats, indent=2))
        summary.append(stats)
        print(f"{left_path.stem}: {seconds:.1f} s, depth p1/p50/p99 {stats['depth_mm_p1_p50_p99']} mm, "
              f"valid {stats['valid_fraction']:.0%}, row offset {stats['row_offset_px']} px, "
              f"feature agreement {stats['feature_agree_px']} px ({stats['n_matches']} matches)")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done in {time.time() - t0:.0f} s")


def list_pairs(args):
    if args.left_dir:
        lefts = sorted(p for p in args.left_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        pairs = [(p, args.right_dir / p.name) for p in lefts if (args.right_dir / p.name).exists()]
        if not pairs:
            raise SystemExit(f"no image in {args.left_dir} has a partner of the same name in {args.right_dir}")
        return pairs[::args.every][:args.max_pairs]
    if args.left:
        return [(args.left, args.right)]
    return [(FS_REPO / "assets" / "left.png", FS_REPO / "assets" / "right.png")]


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def percentiles(values):
    values = values[np.isfinite(values)]
    return [round(float(v), 2) for v in np.percentile(values, [1, 50, 99])] if values.size else None


def feature_check(left, right, disparity):
    """Sparse check with ORB matches: row offset (rectification) and agreement with the dense disparity."""
    orb = cv2.ORB_create(4000)
    gray = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in (left, right)]
    (kl, dl), (kr, dr) = (orb.detectAndCompute(g, None) for g in gray)
    if dl is None or dr is None:
        return {"n_matches": 0, "row_offset_px": None, "feature_agree_px": None}
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dl, dr)
    pl = np.array([kl[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    pr = np.array([kr[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    dy = pl[:, 1] - pr[:, 1]
    sparse = pl[:, 0] - pr[:, 0]
    good = (np.abs(dy) < 4) & (sparse > 0)  # wrong matches land on other rows or the wrong side
    if good.sum() < 10:
        return {"n_matches": int(good.sum()), "row_offset_px": None, "feature_agree_px": None}
    u, v = np.round(pl[good]).astype(int).T
    dense = disparity[v, u]
    return {"n_matches": int(good.sum()),
            "row_offset_px": round(float(np.median(np.abs(dy[good]))), 2),
            "feature_agree_px": round(float(np.median(np.abs(dense - sparse[good]))), 2)}


def preview(left, disparity, depth, max_depth_mm):
    """Left image | disparity (bright = near) | depth (turbo, near = red); each panel at most 640 px wide."""
    def colour(values, lo, hi, reverse=False):
        x = np.clip((np.nan_to_num(values, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
        x = 1 - x if reverse else x
        img = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        img[~np.isfinite(values)] = 0
        return img

    finite = depth[np.isfinite(depth) & (depth <= (max_depth_mm or np.inf))]
    d_lo, d_hi = np.percentile(finite, [2, 98]) if finite.size else (0, 1)
    p_lo, p_hi = np.percentile(disparity, [2, 98])
    panels = [cv2.cvtColor(left, cv2.COLOR_RGB2BGR), colour(disparity, p_lo, p_hi),
              colour(np.where(depth <= (max_depth_mm or np.inf), depth, np.nan), d_lo, d_hi, reverse=True)]
    labels = ["left (rectified)", f"disparity {p_lo:.0f}-{p_hi:.0f} px", f"depth {d_lo:.0f}-{d_hi:.0f} mm"]
    scale = min(1.0, 640 / left.shape[1])
    out = []
    for img, label in zip(panels, labels):
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(img)
    return np.hstack(out)


if __name__ == "__main__":
    main()
