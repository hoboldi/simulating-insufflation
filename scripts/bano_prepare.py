"""Stage 0 of the Bano chain: cache pre/post CT, organ labels and body masks in out_dir/cache.

Run in the uv env on a compute node (needs ~8 GB RAM):
    .venv/bin/python scripts/bano_prepare.py [--config configs/bano_case03.yaml]

Writes
  cache/ct_{pre,post}.npy + .json   full-resolution CT (int16 HU), grid
  cache/work_{pre,post}.npz         work grid (CT / work_factor): ct (strided), body, table, labels 23/24/25..30 (block max)
  cache/prepare.json                volumes, table position, label summary
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import ndimage

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import segmentation as seg  # noqa: E402
from insufflation.bano import Grid, load_config, out_dir, save_json
from insufflation.data import Case
from insufflation.rough_regions import fill_body

LABELS = [22, 23, 24, 25, 26, 27, 28, 29, 30]  # oesophagus, diaphragm, wall, liver, spleen, pancreas, kidneys, rectum


def block_max(mask: np.ndarray, f) -> np.ndarray:
    """Boolean max-pooling by integer factors (keeps thin structures that striding would lose)."""
    f = tuple(int(x) for x in f)
    pad = [(0, (-n) % ff) for n, ff in zip(mask.shape, f)]
    m = np.pad(mask, pad)
    s = m.shape
    return m.reshape(s[0] // f[0], f[0], s[1] // f[1], f[1], s[2] // f[2], f[2]).any(axis=(1, 3, 5))


def body_and_table(ct_work: np.ndarray, body_hu: float) -> tuple[np.ndarray, np.ndarray]:
    tissue = ct_work > body_hu
    lab, n = ndimage.label(tissue)
    sizes = ndimage.sum_labels(tissue, lab, index=np.arange(1, n + 1))
    big = 1 + int(np.argmax(sizes))
    body = lab == big
    # everything else that is large and dense = table / cushions (no tissue of the pig)
    others = np.isin(lab, 1 + np.nonzero(sizes > 2000)[0]) & ~body
    return fill_body(body, "slices"), others


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg["regions"]
    case = Case(cfg["case"])
    cache = out_dir(cfg) / "cache"
    cache.mkdir(exist_ok=True)
    exports = seg.find_exports(case)
    summary = {"case": cfg["case"], "exports": {k: str(v.name) if v else None for k, v in exports.items()}}
    for phase in ("pre", "post"):
        t0 = time.time()
        ct = case.load_ct(phase)
        grid = Grid(ct.data.shape, ct.spacing, ct.origin)
        np.save(cache / f"ct_{phase}.npy", np.ascontiguousarray(ct.data))
        save_json(cache / f"ct_{phase}.json", {**grid.as_dict(), "name": ct.name})
        f = rc["work_factor"]
        wgrid = grid.downsampled(f)
        ct_w = np.ascontiguousarray(ct.data[:: f[0], :: f[1], :: f[2]])
        body, table = body_and_table(ct_w, rc["body_hu"])
        out = {"ct": ct_w, "body": body, "table": table,
               "shape": np.array(wgrid.shape), "spacing": wgrid.spacing, "origin": wgrid.origin}
        vox_ml = float(np.prod(wgrid.spacing)) / 1000
        info = {"load_s": round(time.time() - t0, 1), "grid": grid.as_dict(), "work_grid": wgrid.as_dict(),
                "body_l": float(body.sum()) * vox_ml / 1000}
        if table.any():
            ti = np.argwhere(table)
            bi = np.argwhere(body)
            info["table_centroid_lps"] = wgrid.to_lps(ti.mean(0))
            info["body_centroid_lps"] = wgrid.to_lps(bi.mean(0))
            info["table_minus_body_mm"] = info["table_centroid_lps"] - info["body_centroid_lps"]
        folder = exports.get(phase)
        if folder is not None:
            s = seg.load(folder, ct, seg.FIXES.get((cfg["case"], phase)))
            info["labels_ml"] = {}
            for L in LABELS:
                m = np.zeros(ct.data.shape, bool)
                for layer in s.layers:
                    m |= layer == L
                if m.any():
                    out[f"label{L}"] = block_max(m, f)[: wgrid.shape[0], : wgrid.shape[1], : wgrid.shape[2]]
                    info["labels_ml"][L] = float(m.sum()) * float(np.prod(ct.spacing)) / 1000
            del s
        np.savez_compressed(cache / f"work_{phase}.npz", **out)
        summary[phase] = info
        print(phase, info, flush=True)
        del ct
    save_json(cache / "prepare.json", summary)
    print("done", flush=True)


if __name__ == "__main__":
    main()
