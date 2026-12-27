"""Stage 2 driver (uv env): registration, ground-truth surfaces, baseline and simulation evaluation.

    .venv/bin/python scripts/bano_eval.py register      # post -> pre on spine + pelvis, overlay PNG
    .venv/bin/python scripts/bano_eval.py surfaces      # GT (post, registered) + pre baseline surfaces
    .venv/bin/python scripts/bano_eval.py baseline      # "do nothing": pre surfaces vs GT
    .venv/bin/python scripts/bano_eval.py sim --surfaces outputs/bano03/sim/<run>/surfaces.npz --name <run>

With --final: read the frozen masks (<out_dir>/final_masks, checksums in configs/<out_dir name>_final_masks.sha256, checked on
every call) and write to <out_dir>/eval_final. Without it: the old masks (r2) and <out_dir>/eval, as before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import quick_eval as Q  # noqa: E402
from insufflation import regions as R  # noqa: E402
from insufflation.bano import ABDO, THORAX, Grid, largest_face_component, load_config, load_work, out_dir, save_json, sub  # noqa: E402


FINAL = False  # set by --final


def pre_labels_path(cfg):
    return out_dir(cfg) / ("final_masks/pre_labels.npz" if FINAL else "regions/labels_pre.npz")


def post_eval_path(cfg):
    return out_dir(cfg) / ("final_masks/post_eval.npz" if FINAL else "regions/post_eval.npz")


def registration_path(cfg):
    return out_dir(cfg) / ("final_masks/registration.json" if FINAL else "eval/registration.json")


def eval_dir():
    return "eval_final" if FINAL else "eval"


def check_frozen(cfg):
    """Stop if a frozen file differs from the checksum in git."""
    ref = Path(__file__).resolve().parents[1] / "configs" / f"{out_dir(cfg).name}_final_masks.sha256"
    for line in ref.read_text().splitlines():
        want, name = line.split()
        got = hashlib.sha256((out_dir(cfg) / "final_masks" / name).read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"STOP: frozen file {name} was changed (sha256 {got[:12]}, expected {want[:12]})")
    print("frozen masks: checksums OK")


def roi(cfg):
    """z-range (LPS S, mm) to evaluate: from the caudal end of the pre abdominal block to the cranial end of the
    thoracic block, minus end_margin at the scan ends of both scans."""
    z = np.load(pre_labels_path(cfg))
    g = Grid(z["shape"], z["spacing"], z["origin"])
    lab = z["labels"]
    ka = np.nonzero((lab == ABDO).any((0, 1)))[0]
    kt = np.nonzero((lab == THORAX).any((0, 1)))[0]
    z0, z1 = g.to_lps([0, 0, ka.min()])[2], g.to_lps([0, 0, kt.max()])[2]
    m = cfg["eval"]["end_margin_mm"]
    reg = json.loads(registration_path(cfg).read_text())
    ends = reg["scan_z_pre"] + reg["scan_z_post_in_pre"]
    lo, hi = max(z0, min(ends) + m), min(z1, max(ends) - m)
    lo = max(lo, reg["scan_z_pre"][0] + m, reg["scan_z_post_in_pre"][0] + m)
    hi = min(hi, reg["scan_z_pre"][1] - m, reg["scan_z_post_in_pre"][1] - m)
    return float(lo), float(hi)


def cmd_register(cfg, a):
    ec = cfg["eval"]
    pre, post = load_work(cfg, "pre"), load_work(cfg, "post")
    lab = np.load(pre_labels_path(cfg))["labels"]
    ka = np.nonzero((lab == ABDO).any((0, 1)))[0].min()
    zmin = pre["grid"].to_lps([0, 0, ka])[2]
    zr = (zmin - 80.0, zmin + 40.0)  # pelvis z-range (assumption; same LPS range in post, frames nearly coincide)
    pp = Q.bone_points(pre["ct"], pre["body"], pre["grid"], ec["reg_bone_hu"], ec["reg_spine_halfwidth_mm"], zr, mid_x=ec.get("reg_mid_x_mm"))
    qp = Q.bone_points(post["ct"], post["body"], post["grid"], ec["reg_bone_hu"], ec["reg_spine_halfwidth_mm"], zr, mid_x=ec.get("reg_mid_x_mm"))
    init = np.eye(4)
    t, st = Q.icp(qp, pp, trim=ec["reg_trim"])
    gpost = post["grid"]
    zpost = [gpost.to_lps([0, 0, 0])[2], gpost.to_lps([0, 0, gpost.shape[2] - 1])[2]]
    zpost_in_pre = sorted(Q.apply(t, np.array([[0, 0, zpost[0]], [0, 0, zpost[1]]]))[:, 2].tolist())
    gpre = pre["grid"]
    res = {"T_post_to_pre": t, "icp": st, "pelvis_z_range": zr, "n_pre_points": len(pp), "n_post_points": len(qp),
           "translation_mm": t[:3, 3], "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1, 1)))),
           "scan_z_pre": [gpre.to_lps([0, 0, 0])[2], gpre.to_lps([0, 0, gpre.shape[2] - 1])[2]],
           "scan_z_post_in_pre": zpost_in_pre}
    # residual on ALL bone (incl. ribs) for information: ribs are expected to move
    allpre = gpre.to_lps(np.argwhere((pre["ct"] > ec["reg_bone_hu"]) & pre["body"]))
    allpost = gpost.to_lps(np.argwhere((post["ct"] > ec["reg_bone_hu"]) & post["body"]))
    from scipy.spatial import cKDTree
    d = cKDTree(allpre).query(Q.apply(t, allpost[::4]))[0]
    res["all_bone_residual_mm"] = {"median": float(np.median(d)), "p90": float(np.percentile(d, 90))}
    d0 = cKDTree(pp).query(qp)[0]
    res["spine_pelvis_before_mm"] = {"median": float(np.median(d0)), "mean": float(d0.mean())}
    save_json(sub(cfg, "eval", "registration.json"), res)
    print(json.dumps({k: v for k, v in res.items() if k != "T_post_to_pre"}, indent=1, default=str))
    # overlay: post resampled into the pre work grid
    tinv = np.linalg.inv(t)
    idx = np.indices(gpre.shape, dtype=np.float32).reshape(3, -1).T
    pts = Q.apply(tinv, gpre.to_lps(idx))
    pidx = gpost.to_index(pts).T
    post_in_pre = ndimage.map_coordinates(post["ct"].astype(np.float32), pidx, order=1, cval=-1024).reshape(gpre.shape)
    np.save(sub(cfg, "eval", "post_ct_in_pre_work.npy"), post_in_pre.astype(np.int16))
    bone_post = post_in_pre > ec["reg_bone_hu"]
    bone_pre = (pre["ct"] > ec["reg_bone_hu"]) & pre["body"]
    R.render_overlays(pre["ct"], gpre, {"pre bone": (bone_pre, (255, 60, 60)), "post bone (registered)": (bone_post, (60, 255, 255))},
                      sub(cfg, "png", "registration.png"), f"registration post->pre on spine+pelvis: residual median {st['median_mm']:.2f} mm",
                      n_slices=6, extent=(np.zeros(3, int), np.array(gpre.shape) - 1))


def cmd_surfaces(cfg, a):
    reg = json.loads(registration_path(cfg).read_text())
    t = np.asarray(reg["T_post_to_pre"])
    pz = np.load(post_eval_path(cfg))
    gpost = Grid(pz["shape"], pz["spacing"], pz["origin"])
    gt = {}
    for name, key in (("skin", "body"), ("inner_wall", "cavity"), ("abdominal_viscera", "abdo")):
        v, f = Q.mask_surface(pz[key], gpost)
        gt[name] = (Q.apply(t, v), f)
    lz = np.load(pre_labels_path(cfg))
    g = Grid(lz["shape"], lz["spacing"], lz["origin"])
    lab = lz["labels"]
    pre = {"skin": Q.mask_surface(lab > 0, g), "inner_wall": Q.mask_surface(lab == ABDO, g),
           "abdominal_viscera": Q.mask_surface(lab == ABDO, g)}
    for nm, d in (("gt_surfaces", gt), ("pre_surfaces", pre)):
        np.savez_compressed(sub(cfg, eval_dir(), f"{nm}.npz"), **{f"{k}_v": v for k, (v, f) in d.items()},
                            **{f"{k}_f": f for k, (v, f) in d.items()})
    info = {"gt_gas_ml": float(pz["gas"].sum() * np.prod(gpost.spacing) / 1000),
            "gt_cavity_ml": Q.closed_volume_ml(*gt["inner_wall"]), "gt_viscera_ml": Q.closed_volume_ml(*gt["abdominal_viscera"]),
            "pre_cavity_ml": Q.closed_volume_ml(*pre["inner_wall"])}
    save_json(sub(cfg, eval_dir(), "surfaces.json"), info)
    print(info)


def load_surfaces(path):
    z = np.load(path)
    return {k[:-2]: (z[k], z[k[:-2] + "_f"]) for k in z.files if k.endswith("_v")}


def main_skin(surf: dict) -> dict:
    """Tied meshes: drop small crack remnants inside the body from the skin (see bano.largest_face_component)."""
    if "skin" not in surf:
        return surf
    f = largest_face_component(surf["skin"][1])
    used, f = np.unique(f, return_inverse=True)  # compare() uses all vertices: keep only the used ones
    return dict(surf, skin=(surf["skin"][0][used], f.reshape(-1, 3)))


def evaluate(cfg, sim: dict, name: str, start: dict | None = None) -> dict:
    """start: the run's own start surfaces (mesh at the CT shape). If given, the simulated front lift is measured
    against it instead of the pre mask surface (the smoothed meshes have no teats, which sit in the lift bands)."""
    sim = main_skin(sim)
    gt = load_surfaces(out_dir(cfg) / eval_dir() / "gt_surfaces.npz")
    pre = load_surfaces(out_dir(cfg) / eval_dir() / "pre_surfaces.npz")
    zr = roi(cfg)
    res = {"name": name, "z_range": zr, "metric": Q.compare(sim, gt, zr)}
    zp = cfg["eval"].get("z_min_incl_pelvis_mm")
    if zp is not None and zp < zr[0]:  # second range that includes the pelvis part of the r1 meshes
        res["z_range_incl_pelvis"] = (zp, zr[1])
        res["metric_incl_pelvis"] = Q.compare(sim, gt, (zp, zr[1]))
    # gas volume = cavity volume - viscera volume (closed surfaces)
    pre_visc = pre["abdominal_viscera"]
    res["gas_ml"] = Q.closed_volume_ml(*sim["inner_wall"]) - Q.closed_volume_ml(*sim.get("abdominal_viscera", pre_visc))
    res["gt_gas_ml"] = Q.closed_volume_ml(*gt["inner_wall"]) - Q.closed_volume_ml(*gt["abdominal_viscera"])
    mid_x = float(np.median(pre["skin"][0][:, 0]))
    lab = np.load(pre_labels_path(cfg))
    ga = Grid(lab["shape"], lab["spacing"], lab["origin"])
    ka = np.nonzero((lab["labels"] == ABDO).any((0, 1)))[0]
    za = (max(zr[0], ga.to_lps([0, 0, ka.min()])[2]), min(zr[1], ga.to_lps([0, 0, ka.max()])[2]))
    # dense points on the faces, not vertices: coarse meshes (12 mm edges) leave bins without a front-skin vertex
    lift = lambda surf: Q.front_lift(Q.dense_points(*surf["skin"]), mid_x, za)  # noqa: E731
    y_pre, y_gt, y_sim = lift(pre), lift(gt), lift(sim)
    y_ref = lift(main_skin(start)) if start is not None else y_pre
    res["front_lift_mm"] = {"gt_mean": float(np.nanmean(y_pre - y_gt)), "gt_max": float(np.nanmax(y_pre - y_gt)),
                            "sim_mean": float(np.nanmean(y_ref - y_sim)), "sim_max": float(np.nanmax(y_ref - y_sim)),
                            "sim_reference": "run start surface" if start is not None else "pre mask surface",
                            "z_range": za, "profile_pre": y_pre, "profile_gt": y_gt, "profile_sim": y_sim}
    save_json(sub(cfg, eval_dir(), f"result_{name}.json"), res)
    return res


def print_table(res):
    print(f"== {res['name']}  (z {res['z_range'][0]:.0f}..{res['z_range'][1]:.0f} mm)")
    if "metric_incl_pelvis" in res:
        mp = res["metric_incl_pelvis"]
        print("  " + "  ".join(f"{s}: median {d['sim_to_gt']['q2']:.1f}, mean {d['sim_to_gt']['mean']:.1f} without pelvis / "
                               f"{mp[s]['sim_to_gt']['mean']:.1f} with (z from {res['z_range_incl_pelvis'][0]:.0f})"
                               for s, d in res["metric"].items()))
    for s, d in res["metric"].items():
        f, r = d["sim_to_gt"], d["gt_to_sim"]
        print(f"  {s:18s} sim->gt {f['mean']:6.1f} ± {f['sd']:5.1f}  Q1-3 {f['q1']:5.1f} {f['q2']:5.1f} {f['q3']:5.1f}  max {f['max']:6.1f} | gt->sim {r['mean']:6.1f} ± {r['sd']:5.1f}")
    fl = res["front_lift_mm"]
    print(f"  gas {res['gas_ml']:.0f} mL (viscera = pre if not simulated) (real {res['gt_gas_ml']:.0f}); front lift mean {fl['sim_mean']:.1f} max {fl['sim_max']:.1f} mm (real {fl['gt_mean']:.1f} / {fl['gt_max']:.1f})")


def cmd_baseline(cfg, a):
    pre = load_surfaces(out_dir(cfg) / eval_dir() / "pre_surfaces.npz")
    print_table(evaluate(cfg, pre, "baseline_pre"))


def cmd_sim(cfg, a):
    start = Path(a.surfaces).with_name("surfaces_start.npz")
    print_table(evaluate(cfg, load_surfaces(a.surfaces), a.name, load_surfaces(start) if start.exists() else None))


def viscera_top(v, f, mid_x, half, zr, bin_mm=10.0):
    """Height map of the viscera seen from the front: smallest y (most anterior) per x/z cell; NaN if empty."""
    p = Q.dense_points(v, f)
    xe = np.arange(mid_x - half, mid_x + half + bin_mm / 2, bin_mm)
    ze = np.arange(zr[0], zr[1] + bin_mm / 2, bin_mm)
    i, k = np.digitize(p[:, 0], xe) - 1, np.digitize(p[:, 2], ze) - 1
    ok = (i >= 0) & (i < len(xe) - 1) & (k >= 0) & (k < len(ze) - 1)
    top = np.full((len(xe) - 1, len(ze) - 1), np.inf)
    np.minimum.at(top, (i[ok], k[ok]), p[ok, 1])
    top[~np.isfinite(top)] = np.nan
    return top


def cmd_sink(cfg, a):
    """How far the top (front) of the viscera sinks, in mm, > 0 = away from the front wall. Real: post CT against pre CT
    masks. Simulated: final against the run's own start surface. Same cells for both; the outer 30 % of the half width
    (steep flanks) are left out [A]."""
    gt = load_surfaces(out_dir(cfg) / eval_dir() / "gt_surfaces.npz")["abdominal_viscera"]
    pre = load_surfaces(out_dir(cfg) / eval_dir() / "pre_surfaces.npz")["abdominal_viscera"]
    sim = load_surfaces(a.surfaces)["abdominal_viscera"]
    start = load_surfaces(Path(a.surfaces).with_name("surfaces_start.npz"))["abdominal_viscera"]
    lo, hi = pre[0].min(0), pre[0].max(0)
    mid, half, zr = (lo[0] + hi[0]) / 2, 0.7 * (hi[0] - lo[0]) / 2, (lo[2] + 10, hi[2] - 10)
    t = {n: viscera_top(*s, mid, half, zr) for n, s in (("gt", gt), ("pre", pre), ("sim", sim), ("start", start))}
    real, simd = t["gt"] - t["pre"], t["sim"] - t["start"]
    ok = np.isfinite(real) & np.isfinite(simd)
    third = np.array_split(np.arange(real.shape[1]), 3)
    res = {"name": a.name, "cells": int(ok.sum()), "x_mid": mid, "x_half": half, "z_range": zr}
    for nm, d in (("real", real), ("sim", simd)):
        res[nm] = {"mean": float(d[ok].mean()), "median": float(np.median(d[ok]))}
        for part, c in zip(("caudal", "middle", "cranial"), third):
            res[nm][part] = float(d[:, c][ok[:, c]].mean())
    res["mean_abs_difference"] = float(np.abs(real - simd)[ok].mean())
    save_json(sub(cfg, eval_dir(), f"sink_{a.name}.json"), res)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--config", default=None)
    ap.add_argument("--surfaces")
    ap.add_argument("--name", default="sim")
    ap.add_argument("--final", action="store_true", help="frozen masks, results in eval_final")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.final:
        global FINAL
        FINAL = True
        if a.cmd == "register":
            sys.exit("the registration is frozen together with the masks")
        check_frozen(cfg)
    {"register": cmd_register, "surfaces": cmd_surfaces, "baseline": cmd_baseline, "sim": cmd_sim, "sink": cmd_sink}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
