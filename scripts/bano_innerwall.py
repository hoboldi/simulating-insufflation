"""Correct the abdominal masks (pre and post CT) so that the boundary follows the inner side of the abdominal wall [A].

    .venv/bin/python scripts/bano_innerwall.py --phase pre  --masks abdominal_viscera innerwall_a wallcheck_d
    .venv/bin/python scripts/bano_innerwall.py --phase post --masks abdominal_viscera innerwall_b innerwall_check

masks: old mask, old mask corrected by nnInteractive with points in the wall, independent nnInteractive mask with new
boxes. All three come from nnInteractive on the same CT only (no other scan, no manual labels, no simulation).
Rule: a voxel belongs to the viscera if at least two of the three masks say so (gas inside the old mask is kept). In the
back box (psoas and back muscles, where the independent mask is unsure) the corrected mask decides alone. Kidneys and
bladder are own nnInteractive objects and are always kept.
Writes seg/<phase>_abdominal_viscera_innerwall.npz (work grid) and a log. The old files are not touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, load_work, out_dir, save_json  # noqa: E402

# x0 x1 y0 y1 z0 z1 (LPS mm), read on the raw CTs of case 03; other cases: regions.back_box.<phase> in docs/local, or no box
BACK_BOX = {"pre": (-75, 75, -215, -120, -1812, -1545), "post": (-90, 75, -215, -120, -1812, -1545)}


def fill(m):
    m = ndi.binary_fill_holes(m)
    for k in range(m.shape[2]):
        m[:, :, k] = ndi.binary_fill_holes(m[:, :, k])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", required=True, choices=["pre", "post"])
    ap.add_argument("--masks", nargs=3, required=True, metavar=("OLD", "CORRECTED", "CHECK"))
    ap.add_argument("--keep", nargs="*", default=["kidneys", "bladder"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = load_work(cfg, a.phase)
    g = w["grid"]
    sp, org = np.array(g.spacing), np.array(g.origin)
    ml = float(np.prod(sp)) / 1000
    seg = lambda n: np.load(out_dir(cfg) / "seg" / f"{a.phase}_{n}.npz")["work"]  # noqa: E731
    old, cor, chk = (seg(n) for n in a.masks)
    f = [fill(m) for m in (old, cor, chk)]
    keep = np.zeros(old.shape, bool)
    for n in a.keep:  # pieces of at least 1 mL
        m = seg(n)
        lab, _ = ndi.label(m)
        keep |= m & (np.bincount(lab.ravel())[lab] * ml >= 1.0)
    new = (f[0].astype(np.int8) + f[1] + f[2]) >= 2
    c = [org[i] + np.arange(old.shape[i]) * sp[i] for i in range(3)]
    bb = cfg["regions"].get("back_box", {}).get(a.phase) or (BACK_BOX[a.phase] if cfg["case"].endswith("trial_03") else None)
    box = np.zeros(old.shape, bool)
    if bb:
        b = np.array(bb, float).reshape(3, 2)
        s = [(c[i] >= b[i, 0]) & (c[i] <= b[i, 1]) for i in range(3)]
        box = s[0][:, None, None] & s[1][None, :, None] & s[2][None, None, :]
    new = np.where(box, f[1], new) | keep | (old & (w["ct"] < -300) & (f[1] | f[2]))
    lab, _ = ndi.label(new)
    n = np.bincount(lab.ravel())
    n[0] = 0
    new = lab == n.argmax()
    np.savez_compressed(out_dir(cfg) / "seg" / f"{a.phase}_abdominal_viscera_innerwall.npz", work=new)
    log = {"args": vars(a), "back_box": bb, "old_ml": float(old.sum() * ml),
           "new_ml": float(new.sum() * ml), "removed_ml": float((f[0] & ~new).sum() * ml),
           "added_ml": float((new & ~f[0]).sum() * ml)}
    save_json(out_dir(cfg) / "seg" / f"{a.phase}_abdominal_viscera_innerwall.json", log)
    print({k: round(v, 1) if isinstance(v, float) else v for k, v in log.items() if k != "args"})


if __name__ == "__main__":
    main()
