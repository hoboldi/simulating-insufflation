"""Correct a spot of the pre abdominal mask where the abdominal wall was counted as viscera (stage 1, [A]).

Old mask minus the part that a corrected nnInteractive mask (old mask + negative points in the wall, pre CT only) no
longer contains. Nothing is added and nothing outside the chosen patch changes. The old files are not touched.

    .venv/bin/python scripts/bano_wallfix.py --corrected wallfix_a --seed 75 -285 -1402 --tag wide
    .venv/bin/python scripts/bano_wallfix.py --corrected wallfix_a --seed 75 -285 -1402 --box 30 115 -310 -236 -1450 -1365 --tag narrow
Writes seg/pre_abdominal_viscera_<tag>.npz and regions/labels_pre_<tag>.npz + checks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import regions as R  # noqa: E402
from insufflation.bano import load_config, load_work, out_dir, save_json, sub  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--corrected", required=True, help="region name of the corrected mask in seg/")
    ap.add_argument("--seed", type=float, nargs=3, required=True, help="point (pre LPS mm) inside the wrong patch")
    ap.add_argument("--box", type=float, nargs=6, default=None, help="x0 x1 y0 y1 z0 z1 (mm): change only inside")
    ap.add_argument("--grow-mm", type=float, default=4.5, help="rim of the patch around its >= 3 voxel thick core")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rc = cfg["regions"]
    w = load_work(cfg, "pre")
    g = w["grid"]
    sp, org = np.array(g.spacing), np.array(g.origin)
    ml = float(np.prod(sp)) / 1000
    seg = lambda n: np.load(out_dir(cfg) / "seg" / f"pre_{n}.npz")  # noqa: E731
    z = seg("abdominal_viscera")
    old, new = z["work"], ndi.binary_fill_holes(seg(a.corrected)["work"])
    for k in range(new.shape[2]):
        new[:, :, k] = ndi.binary_fill_holes(new[:, :, k])
    diff = old & ~new
    lab, _ = ndi.label(ndi.binary_erosion(diff), np.ones((3, 3, 3)))
    seed = np.round((np.array(a.seed) - org) / sp).astype(int)
    idx = np.argwhere(lab > 0)
    near = idx[np.argmin((((idx - seed) * sp) ** 2).sum(1))]
    d = ndi.distance_transform_edt(lab != lab[tuple(near)], sampling=sp)
    patch = diff & (d <= a.grow_mm)
    if a.box:
        c = [org[i] + np.arange(old.shape[i]) * sp[i] for i in range(3)]
        b = np.array(a.box).reshape(3, 2)
        keep = [(c[i] >= b[i, 0]) & (c[i] <= b[i, 1]) for i in range(3)]
        patch &= keep[0][:, None, None] & keep[1][None, :, None] & keep[2][None, None, :]
    fixed = old & ~patch
    i = np.argwhere(patch)
    lo, hi = org + i.min(0) * sp, org + i.max(0) * sp
    log = {"tag": a.tag, "corrected": a.corrected, "removed_ml": round(float(patch.sum()) * ml, 1), "box_mm": a.box,
           "extent_mm": [[round(float(u), 1), round(float(v), 1)] for u, v in zip(lo, hi)]}
    np.savez_compressed(out_dir(cfg) / "seg" / f"pre_abdominal_viscera_{a.tag}.npz", work=fixed)
    thor = seg("lungs")["work"] | seg("heart")["work"]
    zc = org[2] + np.arange(old.shape[2]) * sp[2]
    lim = rc.get("pelvic_limit_z_mm")
    if lim is not None:  # as scripts/bano_regions.py build
        fixed = fixed.copy()
        fixed[:, :, zc < lim] = False
    labels, blog = R.build_regions(w, fixed, thor, rc)
    chk = R.check_regions(labels, {k: v for k, v in w.items() if not k.startswith("label")})  # no manual labels
    chk["build_log"], chk["wallfix"] = blog, log
    L0 = np.load(out_dir(cfg) / "regions" / "labels_pre.npz")["labels"]
    ch = L0 != labels
    j = np.argwhere(ch)
    log["label_change_ml"] = round(float(ch.sum()) * ml, 1)
    log["label_change_extent_mm"] = [[round(float(u), 1), round(float(v), 1)] for u, v in
                                     zip(org + j.min(0) * sp, org + j.max(0) * sp)]
    np.savez_compressed(sub(cfg, "regions", f"labels_pre_{a.tag}.npz"), labels=labels, shape=np.array(g.shape),
                        spacing=g.spacing, origin=g.origin)
    save_json(sub(cfg, "regions", f"checks_pre_{a.tag}.json"), chk)
    print(log, "\nflags", chk["flags"], "volumes", chk["volumes_ml"])


if __name__ == "__main__":
    main()
