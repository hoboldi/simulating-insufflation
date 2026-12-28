"""Diagnosis on saved results: where is the viscera error largest, and how much of the missing sinking can come from the
smaller viscera volume in the post CT? Reads the frozen masks and saved runs, starts nothing, changes no mask.

    .venv/bin/python scripts/bano_region_error.py            # -> outputs/bano03/diagnosis/region_error.json + PNGs

Regions [A], geometric, on the pre CT shape of the viscera (start of the run): "sides" = more than 70 % of the local half
width away from the middle (local = per 10 mm slice); the rest in thirds along the body axis: caudal = lower abdomen,
middle, cranial = liver / stomach. Every surface vertex of the evaluation belongs to exactly one region.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bano_eval as E  # noqa: E402
from insufflation import quick_eval as Q  # noqa: E402
from insufflation.bano import ABDO, Grid, load_config, load_work, out_dir, save_json  # noqa: E402

E.FINAL = True
REG = ("cranial (liver/stomach)", "middle", "caudal (lower abdomen)", "sides")
RUNS = (("sc_contact", "Bano with contact"), ("sc_contact_A", "Variant A with contact"))


def regions(v, zr):
    """Region index per vertex from its position in the pre CT shape."""
    b = np.floor(v[:, 2] / 10).astype(int)
    mid, half = np.zeros(len(v)), np.ones(len(v))
    for k in np.unique(b):
        s = np.abs(b - k) <= 1
        lo, hi = v[s, 0].min(), v[s, 0].max()
        mid[b == k], half[b == k] = (lo + hi) / 2, max((hi - lo) / 2, 1)
    r = np.digitize(v[:, 2], np.linspace(*zr, 4)[1:3])  # 0 caudal, 1 middle, 2 cranial
    out = np.array([2, 1, 0])[r]
    out[np.abs(v[:, 0] - mid) > 0.7 * half] = 3
    return out


def stats(d):
    return {"n": int(d.size), "median": float(np.median(d)), "mean": float(d.mean()), "p90": float(np.percentile(d, 90))}


def column_maps(mask, g, xe, ze, t=None):
    """Tissue column per x/z cell (mm along y, mean over the cell) and volume (mL) of a mask, moved with t."""
    p = g.to_lps(np.argwhere(mask))
    if t is not None:
        p = Q.apply(t, p)
    h = np.histogram2d(p[:, 0], p[:, 2], [xe, ze])[0] * float(np.prod(g.spacing))
    return h / ((xe[1] - xe[0]) * (ze[1] - ze[0])), h / 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    dd = od / "diagnosis"
    dd.mkdir(exist_ok=True)
    E.check_frozen(cfg)
    zr = E.roi(cfg)
    gt = E.load_surfaces(od / "eval_final" / "gt_surfaces.npz")
    pre = E.load_surfaces(od / "eval_final" / "pre_surfaces.npz")
    gpts = Q.dense_points(*gt["abdominal_viscera"])
    gpts = gpts[Q.keep_mask(gpts, (zr[0] - 30, zr[1] + 30))]
    from scipy.spatial import cKDTree

    tree = cKDTree(gpts)
    t = np.asarray(json.loads(E.registration_path(cfg).read_text())["T_post_to_pre"])
    ti = np.linalg.inv(t)
    pz = np.load(E.post_eval_path(cfg))
    gpost = Grid(pz["shape"], pz["spacing"], pz["origin"])
    lz = np.load(E.pre_labels_path(cfg))
    gpre = Grid(lz["shape"], lz["spacing"], lz["origin"])
    post_v, pre_v = pz["abdo"], lz["labels"] == ABDO
    pv = pre["abdominal_viscera"][0]
    vz = (pv[:, 2].min(), pv[:, 2].max())
    res = {"regions": REG, "measured": {}, "estimate": {}}

    # ---------------------------------------------------------------- 1. error per region (measured)
    keep_plot = {}
    for name, label in RUNS:
        s0 = E.load_surfaces(od / "sim" / name / "surfaces_start.npz")["abdominal_viscera"]
        s1 = E.load_surfaces(od / "sim" / name / "surfaces_final.npz")["abdominal_viscera"]
        x0, x1 = s0[0], s1[0]
        k = Q.keep_mask(x1, zr)
        d, j = tree.query(x1)
        r = regions(x0, vz)
        ii = np.round(gpost.to_index(Q.apply(ti, x1))).astype(int)
        ok = ((ii >= 0) & (ii < np.array(gpost.shape))).all(1)
        inside = np.zeros(len(x1), bool)
        inside[ok] = post_v[tuple(ii[ok].T)]
        front = x0[:, 1] < np.median(x0[:, 1])
        q = {"all": stats(d[k])}
        for n, nm in enumerate(REG):
            s = k & (r == n)
            q[nm] = {**stats(d[s]), "share_of_total_error": float(d[s].sum() / d[k].sum()),
                     "outside_real_viscera": float((~inside[s]).mean()),
                     "front_mean": float(d[s & front].mean()), "back_mean": float(d[s & ~front].mean())}
        db = tree.query(x0)[0]
        q["do_nothing_same_vertices"] = {nm: float(db[k & (r == n)].mean()) for n, nm in enumerate(REG)}
        res["measured"][name] = q
        keep_plot[name] = dict(x0=x0, x1=x1, f=s1[1], d=d, r=r, k=k, inside=inside, label=label, s0=s0, s1=s1)

    # ---------------------------------------------------------------- 2. volume and sinking (measured)
    w0, w1 = load_work(cfg, "pre"), load_work(cfg, "post")
    ml0, ml1 = float(np.prod(gpre.spacing)) / 1000, float(np.prod(gpost.spacing)) / 1000
    dens = lambda ct: np.clip((ct.astype(np.float32) + 1000) / 1040, 0, 1)  # noqa: E731  # tissue share, 40 HU = 1
    zpost = Q.apply(t, gpost.to_lps(np.stack([np.full(gpost.shape[2], gpost.shape[0] // 2), np.full(gpost.shape[2], gpost.shape[1] // 2),
                                              np.arange(gpost.shape[2])], 1)))[:, 2]
    zpre = gpre.origin[2] + np.arange(gpre.shape[2]) * gpre.spacing[2]
    m = {}
    edges = np.linspace(*vz, 4)
    for nm, ct, body, vi, z, ml in (("pre", w0["ct"], w0["body"], pre_v, zpre, ml0), ("post", w1["ct"], w1["body"], post_v, zpost, ml1)):
        de = dens(ct) * body
        lung = body & (ct < -300) & ~vi
        row = lambda s: {"viscera_tissue_ml": float((de * vi)[:, :, s].sum() * ml), "other_tissue_ml": float((de * (body & ~vi & ~lung))[:, :, s].sum() * ml),
                         "viscera_total_ml": float(vi[:, :, s].sum() * ml), "viscera_gas_ml": float((vi & (ct < -300))[:, :, s].sum() * ml)}  # noqa: E731
        m[nm] = {"viscera_z_range": row((z >= vz[0]) & (z <= vz[1])),
                 **{p: row((z >= lo) & (z < hi + 1e-6)) for p, lo, hi in zip(("caudal", "middle", "cranial"), edges[:3], edges[1:])}}
    res["measured"]["tissue"] = m

    x0 = pv.min(0)[0] - 5
    xe = np.arange(x0, pv.max(0)[0] + 40, 10.0)
    ze = np.arange(vz[0], vz[1] + 10, 10.0)
    cp, vp = column_maps(pre_v, gpre, xe, ze)
    cq, vq = column_maps(post_v, gpost, xe, ze, t)
    lo, hi = pv.min(0), pv.max(0)
    mid, half, szr = (lo[0] + hi[0]) / 2, 0.7 * (hi[0] - lo[0]) / 2, (lo[2] + 10, hi[2] - 10)
    xc, zc = (xe[1:] + xe[:-1]) / 2, (ze[1:] + ze[:-1]) / 2
    win = (np.abs(xc - mid)[:, None] <= half) & ((zc >= szr[0]) & (zc <= szr[1]))[None]  # window of the sinking measure
    dv = vp - vq
    cr = zc >= edges[2]
    res["measured"]["volume_loss_ml"] = {"total": float(dv.sum()), "front_window": float(dv[win].sum()), "sides_and_ends": float(dv[~win].sum()),
                                         "cranial": float(dv[:, cr].sum()), "middle": float(dv[:, (zc >= edges[1]) & ~cr].sum()),
                                         "caudal": float(dv[:, zc < edges[1]].sum()),
                                         "patient_right": float(dv[xc < mid].sum()), "patient_left": float(dv[xc >= mid].sum())}
    # columns: sinking of the top = loss of column height + sinking of the bottom (gaps in the column count to the loss)
    half_w = lambda s: E.viscera_top(*s, mid, half, szr)  # noqa: E731
    flip = lambda s: (s[0] * [1, -1, 1], s[1])  # noqa: E731
    top = {"pre": half_w(pre["abdominal_viscera"]), "post": half_w(gt["abdominal_viscera"])}
    bot = {"pre": -half_w(flip(pre["abdominal_viscera"])), "post": -half_w(flip(gt["abdominal_viscera"]))}
    sink = {}
    ok = np.isfinite(top["pre"] + top["post"])
    for name, _ in RUNS:
        p = keep_plot[name]
        a0, a1 = half_w(p["s0"]), half_w(p["s1"])
        b0, b1 = -half_w(flip(p["s0"])), -half_w(flip(p["s1"]))
        o = ok & np.isfinite(a0 + a1)
        area = float(o.sum()) * 100.0  # mm2
        real, sim = (top["post"] - top["pre"])[o], (a1 - a0)[o]
        c = p["s1"][0]
        sink[name] = {"cells": int(o.sum()), "area_cm2": area / 100, "real_mm": float(real.mean()), "sim_mm": float(sim.mean()),
                      "missing_mm": float(real.mean() - sim.mean()),
                      "real_bottom_mm": float((bot["post"] - bot["pre"])[o].mean()), "sim_bottom_mm": float((b1 - b0)[o].mean()),
                      "real_height_loss_mm": float(((bot["pre"] - top["pre"]) - (bot["post"] - top["post"]))[o].mean()),
                      "sim_height_loss_mm": float(((b0 - a0) - (b1 - a1))[o].mean()), "pre_height_mm": float((bot["pre"] - top["pre"])[o].mean()),
                      "sim_start_ml": Q.closed_volume_ml(*p["s0"]), "sim_end_ml": Q.closed_volume_ml(*p["s1"])}
        del c
    res["measured"]["sinking"] = sink

    # ---------------------------------------------------------------- 3. estimates (assumptions named in the key)
    tot_pre = pre_v.sum() * ml0
    vc = json.loads((od / "eval" / "volume_check_innerwall2.json").read_text())["volumes"]
    tissue_loss = vc["pre"]["tissue_ml"] - vc["post"]["tissue_ml"]  # measured in the CTs, so not written here (public repo)
    for name, _ in RUNS:
        s = sink[name]
        sim_loss = s["sim_start_ml"] - s["sim_end_ml"]
        e = {}
        for loss_nm, loss in (("tissue without bowel gas", tissue_loss), ("the same minus the loss the run already has", tissue_loss - sim_loss)):
            f = loss / tot_pre
            e[loss_nm] = {"loss_ml": loss,
                          "upper bound: all taken from the front window": loss * 1000 / (s["area_cm2"] * 100),
                          "column gets shorter by the volume share": f * s["pre_height_mm"],
                          "shrinks equally in all directions": (1 - (1 - f) ** (1 / 3)) * s["pre_height_mm"]}
            for k_ in list(e[loss_nm])[1:]:
                e[loss_nm][k_] = {"mm": e[loss_nm][k_], "share_of_missing": e[loss_nm][k_] / s["missing_mm"]}
        e["sim_loss_ml"] = sim_loss
        res["estimate"][name] = e

    # ---------------------------------------------------------------- 4. organs (nnInteractive and saved manual labels)
    lab = json.loads((od / "cache" / "prepare.json").read_text())
    org = {nm: {p: lab[p]["labels_ml"].get(str(L)) for p in ("pre", "post")} for nm, L in (("liver", 25), ("spleen", 26), ("kidney r", 28), ("kidney l", 29))}
    kid = np.load(od / "seg" / "pre_kidneys.npz")["work"]
    man = w0["label28"] | w0["label29"]
    from scipy import ndimage as ndi

    extra = kid & ~ndi.binary_dilation(man)
    pre_kid = {"nnInteractive_ml": float(kid.sum() * ml0), "outside_manual_kidney_ml": float(extra.sum() * ml0),
               "of_that_in_final_viscera_mask_ml": float((extra & pre_v).sum() * ml0)}
    votes = sum(np.load(od / "seg" / f"pre_{n}.npz")["work"].astype(int) for n in ("abdominal_viscera", "innerwall_a", "wallcheck_d"))
    pre_kid["of_that_only_kept_because_of_the_kidney_rule_ml"] = float((extra & pre_v & (votes < 2)).sum() * ml0)
    res["measured"]["organs_manual_labels_ml"] = org
    res["measured"]["pre_kidney_mask"] = pre_kid
    # missing volume per box and tissue. The manual labels are block-max pooled on this grid (too large by the same rule in
    # both scans), so only the differences are used
    box = {}
    for ph, w, g, vi, tt in (("pre", w0, gpre, pre_v, None), ("post", w1, gpost, post_v, t)):
        p = g.to_lps(np.argwhere(vi))
        p = Q.apply(tt, p) if tt is not None else p
        hu = w["ct"][vi]
        solid = np.zeros(len(p), bool)
        for L in (25, 26, 28, 29):
            solid |= w[f"label{L}"][vi]
        part = np.clip(np.digitize(p[:, 2], edges[1:3]), 0, 2)
        for i, nm in enumerate(("caudal", "middle", "cranial")):
            for sd, h in (("right", p[:, 0] < mid), ("left", p[:, 0] >= mid)):
                u = (part == i) & h
                box.setdefault(f"{nm} {sd}", {})[ph] = np.array([(u & solid).sum(), (u & ~solid & (hu < -300)).sum(), (u & ~solid & (hu >= -300)).sum()]) * float(np.prod(g.spacing)) / 1000
    res["measured"]["missing_per_box_ml"] = {k: dict(zip(("liver_spleen_kidneys", "bowel_gas", "other_soft_tissue"), (v["pre"] - v["post"]).round(1).tolist())) for k, v in box.items()}
    save_json(dd / "region_error.json", res)
    print(json.dumps(res, indent=1, default=float))
    np.savez_compressed(dd / "maps.npz", xe=xe, ze=ze, loss=cp - cq, win=win, extra=extra)
    plots(cfg, dd, keep_plot, zr, cp - cq, xe, ze, (mid, half, szr), gpre, pre_v, post_v, gpost, t, extra, vz)


def plots(cfg, dd, kp, zr, loss, xe, ze, win, gpre, pre_v, post_v, gpost, t, extra, vz):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import map_coordinates

    ink = "#222222"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink, "axes.spines.top": False, "axes.spines.right": False})
    # ---- error maps: front and back view, and mean per region
    fig, ax = plt.subplots(2, 3, figsize=(15, 11), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for row, (nm, p) in enumerate(kp.items()):
        f = p["f"]
        v0, v1, v2 = (p["x1"][f[:, i]] for i in range(3))
        n = np.cross(v1 - v0, v2 - v0)
        c = (v0 + v1 + v2) / 3
        out = np.sign(np.einsum("ij,ij->i", n, c - p["x1"].mean(0)).sum())
        n = n * out
        d = p["d"][f].mean(1)
        for col, (vw, sg) in enumerate((("front view", -1), ("back view", 1))):
            s = n[:, 1] * sg > 0
            o = np.argsort(c[s, 1] * sg)
            tri = p["x1"][f[s][o]][:, :, [0, 2]]
            if sg > 0:
                tri = tri * [-1, 1]
            from matplotlib.collections import PolyCollection

            pc = PolyCollection(tri, array=d[s][o], cmap="Blues", edgecolors="none", antialiased=False)
            pc.set_clim(0, 20)
            ax[row, col].add_collection(pc)
            ax[row, col].autoscale()
            ax[row, col].set_aspect("equal")
            ax[row, col].axis("off")
            ax[row, col].set_title(f"{p['label']}, {vw}\n(head up, patient {'right' if sg < 0 else 'left'} on the left)", fontsize=10)
            for z in np.linspace(*vz, 4)[1:3]:
                ax[row, col].axhline(z, color="#888888", lw=0.8, ls="--")
        cb = fig.colorbar(pc, ax=ax[row, 1], shrink=0.6)
        cb.set_label("distance to the real viscera surface (mm)")
        b = [p["d"][p["k"] & (p["r"] == i)].mean() for i in range(4)]
        y = np.arange(4)[::-1]
        ax[row, 2].barh(y, b, height=0.55, color="#2a78d6")
        for yy, bb in zip(y, b):
            ax[row, 2].text(0.2, yy, f"{bb:.1f}", va="center", color="white", weight="bold")
        al = p["d"][p["k"]].mean()
        ax[row, 2].axvline(al, color="#888888", lw=1, ls="--")
        ax[row, 2].set_yticks(y, REG)
        ax[row, 2].set_xlim(0, 12)
        ax[row, 2].set_xlabel("mean error (mm)")
        ax[row, 2].set_title(f"{p['label']}: mean error per region\n(dashed line: all vertices, {al:.1f} mm)", fontsize=10)
    fig.suptitle("Viscera error at the end of the run against the post CT mask. Both runs FAILED the 1 mm rule.")
    fig.tight_layout()
    fig.savefig(dd / "error_regions.png", dpi=75)
    plt.close(fig)

    # ---- slices on the post CT (in the pre frame) with the outlines
    ct = np.load(out_dir(cfg) / "eval" / "post_ct_in_pre_work.npy", mmap_mode="r")
    idx = np.indices(gpre.shape, dtype=np.float32).reshape(3, -1).T
    pq = gpost.to_index(Q.apply(np.linalg.inv(t), gpre.to_lps(idx))).T
    real = map_coordinates(post_v.astype(np.float32), pq, order=1).reshape(gpre.shape) > 0.5
    np.savez_compressed(dd / "post_viscera_in_pre.npz", real=real)
    import trimesh

    cols = {"start (pre CT mask)": "#eda100", "real, post CT mask": "#ffffff", "Bano with contact": "#2a78d6", "Variant A": "#e34948"}
    zs = [vz[0] + q * (vz[1] - vz[0]) for q in (0.17, 0.5, 0.75, 0.9)]
    midx = float(np.mean([kp["sc_contact"]["x0"][:, 0].min(), kp["sc_contact"]["x0"][:, 0].max()]))
    xs = [midx - 45, midx, midx + 45]
    fig, ax = plt.subplots(2, 4, figsize=(18, 10))
    e = [gpre.origin[i] + np.array([-0.5, gpre.shape[i] - 0.5]) * gpre.spacing[i] for i in range(3)]
    meshes = {"Bano with contact": trimesh.Trimesh(*kp["sc_contact"]["s1"], process=False), "Variant A": trimesh.Trimesh(*kp["sc_contact_A"]["s1"], process=False)}
    lim = [(gpre.to_lps(np.argwhere(pre_v | real))[:, i].min() - 30, gpre.to_lps(np.argwhere(pre_v | real))[:, i].max() + 30) for i in range(3)]
    lim[1] = (lim[1][0] - 60, lim[1][1])
    ctr = [gpre.origin[i] + np.arange(gpre.shape[i]) * gpre.spacing[i] for i in range(3)]

    def draw(axx, axis, pos, title):
        k = int(round((pos - gpre.origin[axis]) / gpre.spacing[axis]))
        o = [i for i in range(3) if i != axis]
        sl = tuple(k if i == axis else slice(None) for i in range(3))
        im, a_, b_ = np.asarray(ct[sl]).T, real[sl].T, pre_v[sl].T
        axx.imshow(im, cmap="gray", vmin=-300, vmax=300, extent=[*e[o[0]], *e[o[1]]], origin="lower", interpolation="nearest")
        for m_, nm in ((b_, "start (pre CT mask)"), (a_, "real, post CT mask")):
            if m_.any():
                axx.contour(ctr[o[0]], ctr[o[1]], m_, [0.5], colors=cols[nm], linewidths=1.4)
        for nm, me in meshes.items():
            nrm = np.eye(3)[axis]
            seg = trimesh.intersections.mesh_plane(me, nrm, nrm * pos)
            for q in seg:
                axx.plot(q[:, o[0]], q[:, o[1]], color=cols[nm], lw=1.4)
        axx.set_xlim(lim[o[0]])
        axx.set_ylim(lim[o[1]] if axis != 2 else lim[o[1]][::-1])
        if axis == 0:
            pass
        axx.set_aspect("equal")
        axx.axis("off")
        axx.set_title(title, fontsize=10)

    for i, (z, nm) in enumerate(zip(zs, ("lower abdomen", "middle", "liver / stomach", "upper liver / diaphragm"))):
        draw(ax[0, i], 2, z, f"axial, {nm}")
    for i, x in enumerate(xs):
        draw(ax[1, i], 0, x, f"sagittal, {'45 mm to the right' if i == 0 else 'middle' if i == 1 else '45 mm to the left'} (front on the left, head up)")
    # ---- volume loss map
    from matplotlib.colors import LinearSegmentedColormap

    dv = LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#e34948"])
    im = ax[1, 3].imshow(loss.T, origin="lower", extent=[xe[0], xe[-1], ze[0], ze[-1]], cmap=dv, vmin=-60, vmax=60)
    m_, h_, z_ = win
    ax[1, 3].add_patch(plt.Rectangle((m_ - h_, z_[0]), 2 * h_, z_[1] - z_[0], fill=False, color=ink, lw=1))
    for z in np.linspace(*vz, 4)[1:3]:
        ax[1, 3].axhline(z, color="#888888", lw=0.8, ls="--")
    ax[1, 3].set_title("viscera missing in the post CT, mm per column\n(front view; box = area of the sinking measure)", fontsize=10)
    ax[1, 3].axis("off")
    fig.colorbar(im, ax=ax[1, 3], shrink=0.7).set_label("mm (red = missing in post)")
    fig.legend([plt.Line2D([0], [0], color=c, lw=2) for c in cols.values()], list(cols), loc="lower center", ncol=4, facecolor="#777777", labelcolor="white")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(dd / "slices.png", dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    main()
