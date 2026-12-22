"""Report figures (uv env): simulated surfaces as contours on the registered post CT, next to the pre surfaces.

    .venv/bin/python scripts/bano_figures.py --run full_coarse
Writes <out_dir>/png/result_<run>.png (axial + sagittal slices) and mesh_<mesh>.png (mesh cut view).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import Grid, load_config, load_work, out_dir, sub  # noqa: E402

COL = {"skin": "#f4a261", "inner_wall": "#2a9d8f", "abdominal_viscera": "#e63946", "thoracic_viscera": "#457b9d"}


def load_surf(path):
    z = np.load(path)
    return {k[:-2]: (z[k], z[k[:-2] + "_f"]) for k in z.files if k.endswith("_v")}


def section(v, f, origin, normal):
    tm = trimesh.Trimesh(v, f, process=False)
    try:
        return trimesh.intersections.mesh_plane(tm, normal, origin)
    except Exception:
        return np.zeros((0, 2, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--z", type=float, nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    w = load_work(cfg, "pre")
    g = w["grid"]
    post = np.load(od / "eval" / "post_ct_in_pre_work.npy")
    sim = load_surf(od / "sim" / a.run / "surfaces_final.npz")
    pre = load_surf(od / "sim" / a.run / "surfaces_start.npz") if (od / "sim" / a.run / "surfaces_start.npz").is_file() else None
    zs = a.z or [-1700.0, -1600.0, -1500.0, -1400.0, -1300.0]
    mid_x = float(np.median(sim["skin"][0][:, 0]))
    fig, axes = plt.subplots(2, len(zs) + 1, figsize=(4.2 * (len(zs) + 1), 9))
    for c, z in enumerate(zs):
        k = int(round((z - g.origin[2]) / g.spacing[2]))
        for row, (vol, title) in enumerate(((post, "post CT (registered)"), (w["ct"], "pre CT"))):
            ax = axes[row, c]
            img = np.clip(vol[:, :, k].T.astype(float), -400, 400)
            ext = [g.origin[0], g.origin[0] + g.shape[0] * g.spacing[0], g.origin[1] + g.shape[1] * g.spacing[1], g.origin[1]]
            ax.imshow(img, cmap="gray", extent=ext)
            surfs = sim if row == 0 else (pre or {})
            for nm, (v, f) in surfs.items():
                seg = section(v, f, [0, 0, z], [0, 0, 1])
                for s_ in seg:
                    ax.plot(s_[:, 0], s_[:, 1], color=COL.get(nm, "w"), lw=1.0)
            ax.set_title(f"{title}, z={z:.0f}\n{'simulated' if row == 0 else 'pre (start)'} surfaces", fontsize=8)
            ax.axis("off")
    # sagittal near the midline (+40 mm to avoid the ventral appendage)
    xs = mid_x + 40
    i = int(round((xs - g.origin[0]) / g.spacing[0]))
    for row, (vol, surfs) in enumerate(((post, sim), (w["ct"], pre or {}))):
        ax = axes[row, -1]
        img = np.clip(vol[i, :, :].T.astype(float), -400, 400)[::-1]
        ext = [g.origin[1], g.origin[1] + g.shape[1] * g.spacing[1], g.origin[2], g.origin[2] + g.shape[2] * g.spacing[2]]
        ax.imshow(img, cmap="gray", extent=ext, aspect="equal")
        for nm, (v, f) in surfs.items():
            for s_ in section(v, f, [xs, 0, 0], [1, 0, 0]):
                ax.plot(s_[:, 1], s_[:, 2], color=COL.get(nm, "w"), lw=1.0)
        ax.set_ylim(-1850, -1060)
        ax.set_title(f"sagittal x={xs:.0f}", fontsize=8)
        ax.axis("off")
    handles = [plt.Line2D([0], [0], color=c, lw=2) for c in COL.values()]
    fig.legend(handles, list(COL), loc="lower center", ncol=4)
    chk = json.loads((od / "sim" / a.run / "checks.json").read_text())
    fig.suptitle(f"run {a.run}: top = simulated surfaces on the real post CT; bottom = start surfaces on the pre CT. "
                 f"ok={chk.get('ok')}", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out = sub(cfg, "png", f"result_{a.run}.png")
    fig.savefig(out, dpi=65)
    print(out)


if __name__ == "__main__":
    main()
