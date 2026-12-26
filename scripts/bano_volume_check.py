"""Compare the abdominal viscera of the pre and the post CT: volume with and without bowel gas, single organs, limits and
a profile along the body axis (post mapped into the pre frame with the spine + pelvis registration).

    .venv/bin/python scripts/bano_volume_check.py --pre-suffix _innerwall --post-suffix _innerwall2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, load_work, out_dir, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pre-suffix", default="")
    ap.add_argument("--post-suffix", default="")
    ap.add_argument("--gas-hu", type=float, default=-300.0, help="below: bowel gas (includes gas bubbles in the content)")
    ap.add_argument("--bin", type=float, default=40.0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    t = np.asarray(json.loads((od / "eval" / "registration.json").read_text())["T_post_to_pre"])
    lim = cfg["regions"].get("pelvic_limit_z_mm")
    res, prof = {}, {}
    for ph in ("pre", "post"):
        w = load_work(cfg, ph)
        g = w["grid"]
        sp, org = np.array(g.spacing), np.array(g.origin)
        ml = float(np.prod(sp)) / 1000
        if ph == "pre":
            m = np.load(od / "regions" / f"labels_pre{a.pre_suffix}.npz")["labels"] == 3
        else:
            z = np.load(od / "regions" / f"post_eval{a.post_suffix}.npz")
            m = z["abdo"]
        idx = np.argwhere(m)
        x = org + idx * sp
        if ph == "post":
            x = x @ t[:3, :3].T + t[:3, 3]
        hu = w["ct"][m].astype(float)
        gas = hu < a.gas_hu
        # partial gas: soft tissue with small bubbles counts by its density (gas -1000, tissue 40 HU)
        frac = np.clip((40.0 - hu) / 1040.0, 0, 1)
        r = {"total_ml": m.sum() * ml, "gas_ml": gas.sum() * ml, "tissue_ml": (~gas).sum() * ml,
             "tissue_by_density_ml": float((1 - frac).sum() * ml), "z_range_pre_mm": [float(x[:, 2].min()), float(x[:, 2].max())],
             "mean_hu_tissue": float(hu[~gas].mean())}
        if ph == "post":
            r["co2_ml"] = float(z["gas"].sum() * ml)
            r["cavity_ml"] = float(z["cavity"].sum() * ml)
        for organ in ("kidneys", "bladder"):
            f = od / "seg" / f"{ph}_{organ}.npz"
            if f.is_file():
                o = np.load(f)["work"]
                r[f"{organ}_ml"] = float(o.sum() * ml)
                r[f"{organ}_share_in_mask"] = float((o & m).sum() / max(o.sum(), 1))
        res[ph] = r
        prof[ph] = (x[:, 2], gas, ml, 1 - frac)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 1)))
    print("pelvic limit (pre z):", lim)
    e = np.arange(a.bin * np.floor(min(p[0].min() for p in prof.values()) / a.bin), max(p[0].max() for p in prof.values()), a.bin)
    print("z range (pre frame, mm) | tissue pre, post, diff | bowel gas pre, post (mL)")
    rows = []
    for z0 in e:
        v = []
        for ph in ("pre", "post"):
            z, gas, ml, _ = prof[ph]
            s = (z >= z0) & (z < z0 + a.bin)
            v += [(s & ~gas).sum() * ml, (s & gas).sum() * ml]
        rows.append([z0, *v])
        print(f"{z0:6.0f} .. {z0 + a.bin:6.0f} | {v[0]:6.0f} {v[2]:6.0f} {v[0] - v[2]:6.0f} | {v[1]:5.0f} {v[3]:5.0f}")
    save_json(od / "eval" / f"volume_check{a.post_suffix}.json", {"volumes": res, "profile": rows, "args": vars(a)})


if __name__ == "__main__":
    main()
