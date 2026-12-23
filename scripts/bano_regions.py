"""Stage 1 driver (uv env, CPU): overview images, nnInteractive requests, region assembly and checks.

    .venv/bin/python scripts/bano_regions.py overview [--phase pre]
    .venv/bin/python scripts/bano_regions.py request --phase pre --region abdominal_viscera   # waits for the GPU server
    .venv/bin/python scripts/bano_regions.py show --phase pre --region abdominal_viscera --tag it1
    .venv/bin/python scripts/bano_regions.py build            # pre regions -> regions/labels_pre.npz + checks + PNGs
    .venv/bin/python scripts/bano_regions.py build_post       # post: abdominal block + gas cavity (evaluation only)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import regions as R  # noqa: E402
from insufflation.bano import ABDO, THORAX, load_config, load_work, out_dir, save_json, sub  # noqa: E402

COL = {"abdo": (230, 85, 60), "thor": (70, 160, 230), "heart": (200, 60, 200), "gas": (40, 220, 120)}


def seg_work(cfg, phase, region):
    p = out_dir(cfg) / "seg" / f"{phase}_{region}.npz"
    return np.load(p)["work"] if p.is_file() else None


def cmd_overview(cfg, a):
    w = load_work(cfg, a.phase)
    masks = {"body": (w["body"], (120, 120, 255)), "table": (w["table"], (255, 255, 0))}
    outl = {f"BM {L}": (w[f"label{L}"], c) for L, c in ((23, (255, 230, 0)), (24, (0, 255, 0)), (25, (255, 0, 0)))
            if f"label{L}" in w}
    R.render_overlays(w["ct"], w["grid"], masks, sub(cfg, "png", f"overview_{a.phase}.png"),
                      f"{a.phase}: body + table + BM labels", n_slices=7, outlines=outl,
                      extent=(np.zeros(3, int), np.array(w["ct"].shape) - 1))


def cmd_request(cfg, a):
    q = out_dir(cfg) / "nnint_queue"
    name = f"{a.phase}_{a.region}_{int(time.time())}"
    (q / f"{name}.req").write_text(json.dumps({"phase": a.phase, "region": a.region}))
    t0 = time.time()
    while not (q / f"{name}.done").is_file():
        time.sleep(3)
        if time.time() - t0 > 1800:
            sys.exit("timeout")
    res = json.loads((q / f"{name}.done").read_text())
    print(json.dumps(res)[:2000], f"({time.time() - t0:.0f}s)")


def cmd_show(cfg, a):
    w = load_work(cfg, a.phase)
    m = seg_work(cfg, a.phase, a.region)
    g = w["grid"]
    outl = {f"BM {L}": (w[f"label{L}"], c) for L, c in ((23, (255, 230, 0)), (24, (0, 255, 0)), (25, (255, 0, 0)))
            if f"label{L}" in w}
    vol = float(m.sum() * np.prod(g.spacing) / 1000)
    _, ncomp = ndimage.label(m)
    R.render_overlays(w["ct"], g, {a.region: (m, (230, 85, 60))}, sub(cfg, "png", f"seg_{a.phase}_{a.region}_{a.tag}.png"),
                      f"{a.phase} {a.region} {a.tag}: {vol:.0f} mL, {ncomp} comp", n_slices=a.n, outlines=outl,
                      extent=(np.zeros(3, int), np.array(m.shape) - 1) if a.full else None)
    print(f"{a.region}: {vol:.0f} mL, components {ncomp}")


def cmd_build(cfg, a):
    rc = cfg["regions"]
    w = load_work(cfg, "pre")
    abdo = np.zeros(w["body"].shape, bool)
    for r in ([a.seg] if a.seg else rc.get("abdo_masks", ["abdominal_viscera"])):
        m = seg_work(cfg, "pre", r)
        if m is not None:
            abdo |= m
    thor = np.zeros_like(abdo)
    for r in rc.get("thor_masks", ["lungs", "heart"]):
        m = seg_work(cfg, "pre", r)
        if m is not None:
            thor |= m
    lim = rc.get("pelvic_limit_z_mm")
    if lim is not None:  # same anatomical limit as in the post CT (see config)
        g0 = w["grid"]
        zc = g0.origin[2] + np.arange(abdo.shape[2]) * g0.spacing[2]
        print(f"pelvic limit z >= {lim}: removes {int(abdo[:, :, zc < lim].sum())} voxels of the abdominal block")
        abdo[:, :, zc < lim] = False
    labels, log = R.build_regions(w, abdo, thor, rc)
    chk = R.check_regions(labels, w)
    chk["build_log"] = log
    g = w["grid"]
    np.savez_compressed(sub(cfg, "regions", f"labels_pre{a.suffix}.npz"), labels=labels, shape=np.array(g.shape),
                        spacing=g.spacing, origin=g.origin)
    save_json(sub(cfg, "regions", f"checks_pre{a.suffix}.json"), chk)
    print(json.dumps(chk, indent=1))
    masks = R.region_masks_for_render(labels)
    masks.pop("wall")
    outl = {"BM 23": (w["label23"], (255, 230, 0))} if "label23" in w else {}
    if "label24" in w:
        outl["BM 24"] = (w["label24"], (0, 255, 0))
    R.render_overlays(w["ct"], g, masks, sub(cfg, "png", f"regions_pre{a.suffix}.png"), "pre regions (wall = rest of body)",
                      n_slices=7, outlines=outl, extent=(np.zeros(3, int), np.array(labels.shape) - 1))
    # zoom on the diaphragm
    dz = np.argwhere(labels == 2)
    if len(dz):
        R.render_overlays(w["ct"], g, masks, sub(cfg, "png", f"regions_pre_diaphragm{a.suffix}.png"), "pre regions, diaphragm zone",
                          n_slices=7, outlines=outl, extent=(dz.min(0), dz.max(0)))


def cmd_build_post(cfg, a):
    """Post CT (evaluation only): abdominal viscera block (nnInteractive) + gas cavity -> abdominal cavity."""
    rc = cfg["regions"]
    w = load_work(cfg, "post")
    g = w["grid"]
    sp = g.spacing
    body = w["body"]
    abdo = seg_work(cfg, "post", a.seg or "abdominal_viscera")
    lim = rc.get("pelvic_limit_z_mm")
    cranial = np.ones(body.shape, bool)
    if lim is not None:
        # plane z_pre = lim, mapped into the post grid with the registration (post -> pre)
        t = np.asarray(json.loads((out_dir(cfg) / "eval" / "registration.json").read_text())["T_post_to_pre"])
        ii, jj, kk = [g.origin[d] + np.arange(body.shape[d]) * sp[d] for d in range(3)]
        zpre = t[2, 0] * ii[:, None, None] + t[2, 1] * jj[None, :, None] + t[2, 2] * kk[None, None, :] + t[2, 3]
        cranial = zpre >= lim
        abdo = abdo & cranial
    dist_skin = ndimage.distance_transform_edt(body, sampling=sp)
    gas = (w["ct"] < rc["gas_hu"]) & body & (dist_skin > 2.0)
    lab, n = ndimage.label(gas)
    sizes = np.bincount(lab.ravel())[1:]
    cavity_gas = lab == (1 + int(np.argmax(sizes)))
    thor = seg_work(cfg, "post", "lungs")
    if thor is not None:
        cavity_gas &= ~thor
    loops = np.zeros(body.shape, bool)
    for r in a.loops:  # gas-filled bowel loops that float in the CO2: viscera, not gas cavity
        loops |= seg_work(cfg, "post", r)
    loops &= body & cranial
    cavity_gas &= ~loops
    lab, n = ndimage.label(cavity_gas)  # drop pockets cut off by the loops (gas inside the thin bowel wall)
    if n > 1:
        cavity_gas = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    abdo = (abdo | loops) & body & ~cavity_gas
    abdo = R.largest_component(R.fill_holes_3d_and_slices(ndimage.binary_closing(abdo, R.ball(3.0 / sp))) & ~cavity_gas)
    cavity = R.fill_holes_3d_and_slices(ndimage.binary_closing(cavity_gas | abdo, R.ball(3.0 / sp)))
    cavity = R.largest_component(cavity & body & cranial)
    vox_ml = float(np.prod(sp)) / 1000
    info = {"gas_cavity_ml": float(cavity_gas.sum() * vox_ml), "abdo_ml": float(abdo.sum() * vox_ml),
            "abdominal_cavity_ml": float(cavity.sum() * vox_ml), "body_ml": float(body.sum() * vox_ml)}
    np.savez_compressed(sub(cfg, "regions", f"post_eval{a.suffix}.npz"), abdo=abdo, cavity=cavity, gas=cavity_gas, body=body,
                        shape=np.array(g.shape), spacing=sp, origin=g.origin)
    save_json(sub(cfg, "regions", f"checks_post{a.suffix}.json"), info)
    print(json.dumps(info, indent=1))
    R.render_overlays(w["ct"], g, {"abdo viscera": (abdo, COL["abdo"]), "gas cavity": (cavity_gas, COL["gas"])},
                      sub(cfg, "png", f"regions_post{a.suffix}.png"), "post (evaluation only): abdominal viscera + gas cavity",
                      n_slices=7, outlines={"abdominal cavity": (cavity, (255, 255, 255))},
                      extent=(np.zeros(3, int), np.array(body.shape) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", default="pre")
    ap.add_argument("--region", default="abdominal_viscera")
    ap.add_argument("--tag", default="it1")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--seg", default=None, help="build / build_post: use this abdominal mask of seg/ instead")
    ap.add_argument("--suffix", default="", help="build / build_post: suffix of the output files, e.g. _innerwall")
    ap.add_argument("--loops", nargs="*", default=[], help="build_post: masks of gas-filled bowel loops in the CO2")
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"overview": cmd_overview, "request": cmd_request, "show": cmd_show, "build": cmd_build,
     "build_post": cmd_build_post}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
