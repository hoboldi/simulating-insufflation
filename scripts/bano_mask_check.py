"""Check pre and post masks before they are frozen: wall thickness, volumes, kidneys, pelvic limit, and overlay images.

    .venv/bin/python scripts/bano_mask_check.py --config configs/bano_case10.yaml --pre labels_pre_innerwall --post post_eval_innerwall
Reads regions/<pre>.npz, regions/<post>.npz and seg/*_kidneys.npz. Writes <out>/mask_check.json and PNGs (default out: check/).

Wall thickness = distance from a voxel on the border of the abdominal cavity to the nearest point outside the body.
Pre: border of the viscera block next to the wall region (not next to the diaphragm). Post: border of gas + viscera.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import quick_eval as Q  # noqa: E402
from insufflation.bano import ABDO, DIAPHRAGM, THORAX, WALL, load_config, load_ct_cache, load_work, out_dir, save_json  # noqa: E402

THIN_MM = 10.0


def wall_thickness(border, body, g):
    d = ndi.distance_transform_edt(body, sampling=g.spacing)
    idx = np.argwhere(border)
    v = d[border]
    s = {"n": int(v.size), "min": float(v.min()), "p1": float(np.percentile(v, 1)), "p5": float(np.percentile(v, 5)), "median": float(np.median(v)),
         "share_below_10mm": float((v < 10).mean()), "share_below_6mm": float((v < 6.0).mean())}
    lab, n = ndi.label(ndi.binary_dilation(border & (d < THIN_MM)), np.ones((3, 3, 3)))
    spots = []
    lv = lab[tuple(idx.T)]
    for i in range(1, n + 1):
        q = (lv == i) & (v < THIN_MM)
        if q.sum() < 25:  # about 1 cm2
            continue
        p = g.to_lps(idx[q])
        spots.append({"voxels": int(q.sum()), "area_cm2": float(q.sum() * g.spacing[0] * g.spacing[2] / 100), "min_mm": float(v[q].min()),
                      "median_mm": float(np.median(v[q])), "centre_lps": p.mean(0).round(0).tolist(),
                      "centre_ct_index": (idx[q].mean(0) * np.array([2, 2, 3])).round(0).astype(int).tolist(),
                      "z_range": [float(p[:, 2].min()), float(p[:, 2].max())]})
    s["thin_spots"] = sorted(spots, key=lambda q: -q["voxels"])
    return s, idx, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pre", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--out", default="check")
    ap.add_argument("--no-images", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    dd = od / a.out
    dd.mkdir(exist_ok=True)
    t = np.asarray(json.loads((od / "eval" / "registration.json").read_text())["T_post_to_pre"])
    lim = cfg["regions"]["pelvic_limit_z_mm"]
    w = {p: load_work(cfg, p) for p in ("pre", "post")}
    lab = np.load(od / "regions" / f"{a.pre}.npz")["labels"]
    pz = np.load(od / "regions" / f"{a.post}.npz")
    visc = {"pre": lab == ABDO, "post": pz["abdo"]}
    ball = ndi.generate_binary_structure(3, 1)
    dia = ndi.binary_dilation(np.isin(lab, (DIAPHRAGM, THORAX)), ball, iterations=2)
    b0 = visc["pre"] & ndi.binary_dilation(lab == WALL, ball) & ~dia
    cav = pz["cavity"] | pz["gas"] | pz["abdo"]
    b1 = cav & ~ndi.binary_erosion(cav, ball)
    res = {}
    keep = {}
    for ph, border in (("pre", b0), ("post", b1)):
        g = w[ph]["grid"]
        k = np.argwhere(border)
        z = g.to_lps(k)
        if ph == "post":
            z = Q.apply(t, z)
        ok = z[:, 2] > lim + 10  # the cut plane at the pelvis is no wall
        border = border.copy()
        border[tuple(k[~ok].T)] = False
        s, idx, v = wall_thickness(border, w[ph]["body"], g)
        p = g.to_lps(idx)
        keep[ph] = (Q.apply(t, p) if ph == "post" else p, v)
        ml = float(np.prod(g.spacing)) / 1000
        m = visc[ph]
        zz = g.to_lps(np.argwhere(m))
        zz = Q.apply(t, zz) if ph == "post" else zz
        gas = m & (w[ph]["ct"] < -300)
        r = {"wall_thickness_mm": s, "viscera_ml": float(m.sum() * ml), "viscera_gas_ml": float(gas.sum() * ml),
             "viscera_without_gas_ml": float((m & ~gas).sum() * ml), "z_range_pre_frame": [float(zz[:, 2].min()), float(zz[:, 2].max())],
             "components": int(ndi.label(m, np.ones((3, 3, 3)))[1])}
        kf = od / "seg" / f"{ph}_kidneys.npz"
        if kf.is_file():
            kid = np.load(kf)["work"]
            l2, n2 = ndi.label(kid)
            r["kidneys_ml"] = sorted((np.bincount(l2.ravel())[1:] * ml).round(1).tolist())[::-1][:3]
            r["kidneys_share_in_viscera"] = float((kid & m).sum() / max(kid.sum(), 1))
        if ph == "post":
            r["co2_ml"] = float(pz["gas"].sum() * ml)
        res[ph] = r
    a0, a1 = res["pre"], res["post"]
    res["difference_ml"] = {"viscera": a0["viscera_ml"] - a1["viscera_ml"], "without_gas": a0["viscera_without_gas_ml"] - a1["viscera_without_gas_ml"],
                            "without_gas_percent": 100 * (1 - a1["viscera_without_gas_ml"] / a0["viscera_without_gas_ml"])}
    save_json(dd / "mask_check.json", res)
    print(json.dumps(res, indent=1, default=float))
    if not a.no_images:
        images(cfg, dd, w, lab, pz, keep, lim, t)


def images(cfg, dd, w, lab, pz, thick, lim, t):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    od = out_dir(cfg)
    f = np.array(cfg["regions"]["work_factor"])
    kid = {}
    for p in ("pre", "post"):
        q = od / "seg" / f"{p}_kidneys.npz"
        kid[p] = np.load(q)["work"] if q.is_file() else np.zeros(w[p]["body"].shape, bool)
    outl = {"pre": [("viscera", lab == ABDO, "#ff4040"), ("diaphragm", lab == DIAPHRAGM, "#ffe030"), ("lungs + heart", lab == THORAX, "#40a0ff"), ("kidneys", kid["pre"], "#40ff60")],
            "post": [("CO2", pz["gas"], "#30e0ff"), ("viscera", pz["abdo"], "#ff4040"), ("kidneys", kid["post"], "#40ff60")]}
    for ph in ("pre", "post"):
        ct, g = load_ct_cache(cfg, ph)
        gw = w[ph]["grid"]
        m = np.any([o[1] for o in outl[ph]], axis=0) if ph == "post" else np.isin(lab, (ABDO, DIAPHRAGM))
        i = np.argwhere(m)
        lo, hi = i.min(0), i.max(0)
        for name, axis, n, cols in (("axial", 2, 12, 4), ("coronal", 1, 6, 3), ("sagittal", 0, 6, 3)):
            pos = np.linspace(lo[axis], hi[axis], n + 2)[1:-1].astype(int)
            o = [x for x in range(3) if x != axis]
            pad = 14
            x0, x1, y0, y1 = max(lo[o[0]] - pad, 0), hi[o[0]] + pad, max(lo[o[1]] - pad, 0), hi[o[1]] + pad
            asp = gw.spacing[o[1]] / gw.spacing[o[0]]
            rows = -(-n // cols)
            s = 5.0
            fig, ax = plt.subplots(rows, cols, figsize=(s * cols, s * asp * (y1 - y0) / (x1 - x0) * rows + 0.6), squeeze=False)
            for q, k in zip(ax.flat, pos):
                sl = [slice(None)] * 3
                c = int(k * f[axis])
                sl[axis] = slice(max(c - 3, 0), c + 4)
                im = np.clip(np.asarray(ct[tuple(sl)]), -300, 400).astype(np.float32).mean(axis)
                im = ndi.gaussian_filter(im, 1.0)
                q.imshow(im.T, cmap="gray", vmin=-120, vmax=180, extent=[-0.5 / f[o[0]], (im.shape[0] - 0.5) / f[o[0]], (im.shape[1] - 0.5) / f[o[1]], -0.5 / f[o[1]]], interpolation="nearest")
                for _, mm, col in outl[ph]:
                    z = np.take(mm, k, axis).T
                    if z.any():
                        q.contour(z, [0.5], colors=col, linewidths=1.1)
                if axis != 2:
                    zc = gw.origin[2] + np.arange(gw.shape[2]) * gw.spacing[2]
                    q.axhline(np.argmin(np.abs(zc + (t[2, 3] if ph == "post" else 0) - lim)), color="#ff9020", lw=1, ls="--")
                q.set_xlim(x0, x1)
                q.set_ylim((y1, y0) if axis == 2 else (y0, y1))
                q.set_aspect(asp)
                q.axis("off")
                q.set_title(f"{'ijk'[axis]} = {c}", fontsize=10)
            h = [plt.Line2D([0], [0], color=c, lw=2) for _, _, c in outl[ph]]
            lb = [n_ for n_, _, _ in outl[ph]]
            if axis != 2:
                h.append(plt.Line2D([0], [0], color="#ff9020", lw=1.5, ls="--"))
                lb.append("pelvic limit")
            fig.legend(h, lb, loc="upper right", ncol=len(lb), facecolor="#444444", labelcolor="white", fontsize=11)
            fig.suptitle(f"{cfg['case']} {ph} CT, {name}", x=0.01, ha="left", fontsize=13)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            fig.savefig(dd / f"overlay_{ph}_{name}.png", dpi=72)
            plt.close(fig)
    # wall thickness unrolled around the body axis: angle x height, minimum per cell
    fig, ax = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for q, ph in zip(ax, ("pre", "post")):
        p, v = thick[ph]
        c = np.median(p[:, :2], 0) if ph == "pre" else np.median(thick["pre"][0][:, :2], 0)
        ang = np.degrees(np.arctan2(p[:, 0] - c[0], -(p[:, 1] - c[1])))  # 0 = front, + = patient left
        A, Z = np.arange(-180, 181, 6.0), np.arange(p[:, 2].min(), p[:, 2].max() + 8, 8.0)
        m = np.full((len(A) - 1, len(Z) - 1), np.inf)
        np.minimum.at(m, (np.clip(np.digitize(ang, A) - 1, 0, len(A) - 2), np.clip(np.digitize(p[:, 2], Z) - 1, 0, len(Z) - 2)), v)
        m[~np.isfinite(m)] = np.nan
        im = q.imshow(m.T, origin="lower", aspect="auto", extent=[-180, 180, Z[0], Z[-1]], cmap="Blues", vmin=0, vmax=40)
        q.contour((A[1:] + A[:-1]) / 2, (Z[1:] + Z[:-1]) / 2, np.nan_to_num(m.T, nan=99), [THIN_MM], colors="#e34948", linewidths=1.5)
        q.set_title(f"{ph}: smallest wall, red < {THIN_MM:.0f} mm")
        q.set_xlabel("angle around the body (0 = front, + = patient left, deg)")
    ax[0].set_ylabel("z, pre CT frame (mm)")
    fig.colorbar(im, ax=ax).set_label("mm")
    fig.savefig(dd / "wall_thickness.png", dpi=75)
    plt.close(fig)


if __name__ == "__main__":
    main()
