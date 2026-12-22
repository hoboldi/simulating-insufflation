"""Precompute the small files for the Bano viewer (uv env).

    .venv/bin/python scripts/bano_pack_viewer.py --runs full_coarse [other runs ...]
Writes <out_dir>/viewer/pack.npz (CT work grid pre + registered post, region labels, GT surfaces) and
<out_dir>/viewer/run_<name>.npz (surfaces, frames of the surface nodes, per-vertex error at the end).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import quick_eval as Q  # noqa: E402
from insufflation.bano import largest_face_component, load_config, load_work, out_dir, save_json, sub  # noqa: E402

SURF = ("skin", "inner_wall", "abdominal_viscera", "thoracic_viscera")


def decimate(v, f, target):
    if len(f) <= target:
        return v, f
    import fast_simplification

    v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), 1 - target / len(f))
    return v2, f2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    w = load_work(cfg, "pre")
    lab = np.load(od / "regions" / "labels_pre.npz")["labels"]
    post = np.load(od / "eval" / "post_ct_in_pre_work.npy")
    gt = {}
    z = np.load(od / "eval" / "gt_surfaces.npz")
    for k in ("skin", "inner_wall", "abdominal_viscera"):
        v, f = decimate(z[f"{k}_v"], z[f"{k}_f"], 80000)
        gt[f"gt_{k}_v"], gt[f"gt_{k}_f"] = v.astype(np.float32), f.astype(np.int32)
    g = w["grid"]
    np.savez_compressed(sub(cfg, "viewer", "pack.npz"), ct_pre=w["ct"], ct_post=post, labels=lab,
                        shape=np.array(g.shape), spacing=g.spacing, origin=g.origin, **gt)
    tables = {}
    for p in sorted((od / "eval").glob("result_*.json")):
        tables[p.stem[7:]] = json.loads(p.read_text())
    save_json(sub(cfg, "viewer", "results.json"), tables)
    gt_full = {k: (z[f"{k}_v"], z[f"{k}_f"]) for k in ("skin", "inner_wall", "abdominal_viscera")}
    for run in a.runs:
        r = np.load(od / "sim" / run / "result.npz")
        mesh_name = json.loads((od / "sim" / run / "checks.json").read_text())["mesh"]
        m = np.load(od / "mesh" / f"{mesh_name}.npz")
        if r["frames"].shape[1] != len(m["points"]):
            print("skip", run, "(wall-only run: reduced mesh, not supported by the viewer)")
            continue
        surf = {s: m[f"surf_{s}"] for s in SURF}
        surf["skin"] = largest_face_component(surf["skin"])  # drop crack remnants inside the body
        nodes = np.unique(np.concatenate([surf[s].ravel() for s in SURF]))
        remap = -np.ones(len(m["points"]), np.int64)
        remap[nodes] = np.arange(len(nodes))
        out = {"frames": r["frames"][:, nodes].astype(np.float32), "times": r["times"],
               "ct_pos": r["ct"][nodes].astype(np.float32), "rest": r["rest"][nodes].astype(np.float32)}
        for s in SURF:
            out[f"{s}_f"] = remap[surf[s]].astype(np.int32)
            if s in gt_full:
                ids = np.unique(out[f"{s}_f"])
                err = np.full(len(nodes), np.nan, np.float32)
                err[ids] = Q.vertex_errors(r["final"][nodes][ids], gt_full[s])
                out[f"{s}_err"] = err
                err0 = np.full(len(nodes), np.nan, np.float32)
                err0[ids] = Q.vertex_errors(r["ct"][nodes][ids], gt_full[s])
                out[f"{s}_err_pre"] = err0
        np.savez_compressed(sub(cfg, "viewer", f"run_{run}.npz"), **out)
        print("packed", run, len(nodes), "surface nodes,", len(out["frames"]), "frames")


if __name__ == "__main__":
    main()
