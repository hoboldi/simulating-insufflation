"""Viewer for the Bano 2012 reproduction (track A). Reads only the small precomputed files in
<out_dir>/viewer/ (scripts/bano_pack_viewer.py), stays well below 4 GB RAM.

    .venv/bin/python -m insufflation.bano_viewer [--port 8082]
Then open the port in VS Code (Ports tab) or tunnel <node>:8082.

Shows: CT slices (pre or registered post) with the region overlay; meshes per region; slider from the pre state
(CT shape) through the simulation frames to the inflated end state; simulated vs real post surfaces with
error colours; table of numbers (baseline and runs).
"""

from __future__ import annotations

import argparse
import json
import threading
import time

import numpy as np
import trimesh
import viser

from .bano import REGION_COLORS, load_config, out_dir

S = 0.001  # mm -> m in the 3D scene
SURF_COL = {"skin": (230, 200, 170), "inner_wall": REGION_COLORS[1], "abdominal_viscera": REGION_COLORS[3],
            "thoracic_viscera": REGION_COLORS[4]}
REG_RGB = np.array([[0, 0, 0], [90, 200, 120], [240, 200, 40], [230, 85, 60], [70, 160, 230]], float) / 255


def err_colors(e, vmax=30.0):
    """Blue (0 mm) -> green -> yellow -> red (>= vmax). NaN grey."""
    x = np.clip(np.nan_to_num(e, nan=-1) / vmax, 0, 1)
    import matplotlib

    c = (matplotlib.colormaps["turbo"](x)[:, :3] * 255).astype(np.uint8)
    c[np.isnan(e)] = 128
    return c


def table_md(results: dict) -> str:
    rows = ["| run | skin | inner wall | viscera | gas mL | front lift mm |", "|---|---|---|---|---|---|"]
    for name, r in results.items():
        m = r["metric"]
        cell = lambda s: f"{m[s]['sim_to_gt']['mean']:.1f} ± {m[s]['sim_to_gt']['sd']:.1f}" if s in m else "–"  # noqa: E731
        fl = r["front_lift_mm"]
        rows.append(f"| {name} | {cell('skin')} | {cell('inner_wall')} | {cell('abdominal_viscera')} | "
                    f"{r['gas_ml']:.0f} (real {r['gt_gas_ml']:.0f}) | {fl['sim_mean']:.0f} (real {fl['gt_mean']:.0f}) |")
    rows.append("| Bano pig 1 (paper) | 3.2 ± 2.2 | 3.4 ± 3.0 | 2.9 ± 3.5 | | |")
    return "Mean ± SD distance sim → GT (mm)\n\n" + "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", type=int, default=8082)
    a = ap.parse_args()
    if a.port in (8080, 8081):
        raise SystemExit("ports 8080/8081 are reserved for the other viewers")
    cfg = load_config(a.config)
    vd = out_dir(cfg) / "viewer"
    pack = np.load(vd / "pack.npz")
    ct = {"pre": pack["ct_pre"], "post (registered)": pack["ct_post"]}
    labels = pack["labels"]
    sp, org = pack["spacing"], pack["origin"]
    runs = {p.stem[4:]: dict(np.load(p)) for p in sorted(vd.glob("run_*.npz"))}
    results = json.loads((vd / "results.json").read_text()) if (vd / "results.json").is_file() else {}
    center = (org + np.array(labels.shape) * sp / 2) * S

    server = viser.ViserServer(port=a.port, label="Bano case 03")
    server.scene.set_up_direction("-y")  # LPS: anterior (-y) up for a supine pig
    lock = threading.Lock()
    tabs = server.gui.add_tab_group()

    # ---------------------------------------------------------------- 3D tab
    t3 = tabs.add_tab("3D")
    with t3:
        run_dd = server.gui.add_dropdown("run", list(runs) or ["(none)"])
        frame_sl = server.gui.add_slider("pre → inflated", 0, 1, 1, 0)
        frame_lbl = server.gui.add_markdown("")
        play = server.gui.add_checkbox("play", False)
        show = {s: server.gui.add_checkbox(f"sim {s}", s in ("skin", "abdominal_viscera")) for s in SURF_COL}
        color_mode = server.gui.add_dropdown("colour", ["regions", "error vs post (end state)"])
        gt_show = {s: server.gui.add_checkbox(f"real post {s}", False) for s in ("skin", "inner_wall", "abdominal_viscera")}
        opacity = server.gui.add_slider("sim opacity", 0.1, 1.0, 0.05, 0.8)
        server.gui.add_markdown("Error colours: turbo, 0 mm (blue) → 30 mm (red). Grey = not evaluated.")

    def draw(_=None):
        with lock:
            run = runs.get(run_dd.value)
            if run is None:
                return
            nfr = len(run["frames"])
            frame_sl.max = nfr  # 0 = CT shape (pre), 1..nfr = simulation frames
            i = int(frame_sl.value)
            if i == 0:
                x, label = run["ct_pos"], "pre-op CT shape"
            else:
                x = run["frames"][min(i, nfr) - 1]
                label = f"simulation t = {run['times'][min(i, nfr) - 1]:.2f} s (frame {i}/{nfr})"
            frame_lbl.content = label
            for s, cb in show.items():
                f = run[f"{s}_f"]
                if not cb.value or len(f) == 0:
                    server.scene.add_mesh_simple(f"/sim/{s}", np.zeros((3, 3)), np.array([[0, 1, 2]]), visible=False)
                    continue
                if color_mode.value.startswith("error") and f"{s}_err" in run:
                    e = run[f"{s}_err"] if i == nfr else run[f"{s}_err_pre"] if i == 0 else run[f"{s}_err"]
                    tm = trimesh.Trimesh(x * S, f, process=False)
                    tm.visual.vertex_colors = np.c_[err_colors(e), np.full(len(e), 255)]
                    server.scene.add_mesh_trimesh(f"/sim/{s}", tm)
                else:
                    server.scene.add_mesh_simple(f"/sim/{s}", x * S, f, color=SURF_COL[s], opacity=opacity.value,
                                                 side="double")
            for s, cb in gt_show.items():
                server.scene.add_mesh_simple(f"/gt/{s}", pack[f"gt_{s}_v"] * S, pack[f"gt_{s}_f"], color=(200, 200, 255),
                                             opacity=0.35, side="double", visible=cb.value)

    for h in [run_dd, frame_sl, color_mode, opacity, *show.values(), *gt_show.values()]:
        h.on_update(draw)

    # ---------------------------------------------------------------- CT tab
    tc = tabs.add_tab("CT")
    with tc:
        ct_dd = server.gui.add_dropdown("volume", list(ct))
        ax_dd = server.gui.add_dropdown("plane", ["axial", "coronal", "sagittal"])
        idx_sl = server.gui.add_slider("slice", 0, labels.shape[2] - 1, 1, labels.shape[2] // 2)
        ov = server.gui.add_checkbox("region overlay (pre regions)", True)
        img = server.gui.add_image(np.zeros((8, 8, 3), np.uint8), label="slice")
        server.gui.add_markdown("Regions: green wall, yellow diaphragm, red abdominal viscera, blue thoracic viscera. "
                                "Overlay always shows the PRE regions (on the post CT it shows how things moved).")

    def draw_ct(_=None):
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[ax_dd.value]
        idx_sl.max = labels.shape[axis] - 1
        k = int(min(idx_sl.value, labels.shape[axis] - 1))
        sl = [slice(None)] * 3
        sl[axis] = k
        v = ct[ct_dd.value][tuple(sl)].astype(float)
        g = np.clip((v + 400) / 800, 0, 1)
        rgb = np.repeat(g[..., None], 3, -1)
        if ov.value:
            lab = labels[tuple(sl)]
            m = lab > 1
            rgb[m] = 0.55 * rgb[m] + 0.45 * REG_RGB[lab[m]]
            w = lab == 1
            rgb[w] = 0.85 * rgb[w] + 0.15 * REG_RGB[1]
        im = np.transpose(rgb, (1, 0, 2))
        other = [x for x in range(3) if x != axis]
        if axis != 2:
            im = im[::-1]
        # isotropic display: repeat rows according to the spacing ratio
        ratio = sp[other[1]] / sp[other[0]]
        rows = np.round(np.arange(0, im.shape[0], 1 / ratio)).astype(int)
        im = im[np.clip(rows, 0, im.shape[0] - 1)]
        img.image = (im * 255).astype(np.uint8)

    for h in [ct_dd, ax_dd, idx_sl, ov]:
        h.on_update(draw_ct)

    # ---------------------------------------------------------------- numbers tab
    tn = tabs.add_tab("Numbers")
    with tn:
        server.gui.add_markdown(table_md(results) if results else "no results yet")

    @server.on_client_connect
    def _(client):
        client.camera.position = tuple(center + np.array([0.0, -1.2, 0.0]))
        client.camera.look_at = tuple(center)

    draw()
    draw_ct()
    print(f"viewer ready on port {a.port}", flush=True)
    while True:
        time.sleep(0.3)
        if play.value and runs.get(run_dd.value) is not None:
            frame_sl.value = (int(frame_sl.value) + 1) % (int(frame_sl.max) + 1)


if __name__ == "__main__":
    main()
