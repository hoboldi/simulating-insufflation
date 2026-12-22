"""Render one CT slice (full grid) with index ticks, to pick nnInteractive prompts.
    .venv/bin/python scripts/bano_slice.py --phase pre --axis k --index 1122 [--mask pre_lungs]"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, load_ct_cache, out_dir, sub  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--phase", default="pre"); ap.add_argument("--axis", default="k")
ap.add_argument("--index", type=int, nargs="+"); ap.add_argument("--mask", nargs="*", default=[]); ap.add_argument("--config")
a = ap.parse_args(); cfg = load_config(a.config); ct, g = load_ct_cache(cfg, a.phase)
ax_i = "ijk".index(a.axis)
masks = []
for m in a.mask:
    z = np.load(out_dir(cfg) / "seg" / f"{m}.npz"); full = np.zeros(ct.shape, bool); o = z["offset"]; s = z["mask"].shape
    full[o[0]:o[0]+s[0], o[1]:o[1]+s[1], o[2]:o[2]+s[2]] = z["mask"]; masks.append(full)
fig, axes = plt.subplots(1, len(a.index), figsize=(9 * len(a.index), 9), squeeze=False)
for ax, idx in zip(axes[0], a.index):
    sl = [slice(None)] * 3; sl[ax_i] = idx
    img = np.clip(np.asarray(ct[tuple(sl)], float), -400, 400).T
    other = [x for x in range(3) if x != ax_i]
    ext = [0, ct.shape[other[0]], ct.shape[other[1]], 0]
    ax.imshow(img, cmap="gray", extent=ext, aspect=g.spacing[other[1]] / g.spacing[other[0]])
    for m, c in zip(masks, ["r", "c", "m", "y"]):
        ax.contour(m[tuple(sl)].T, levels=[0.5], colors=c, linewidths=0.8, extent=[0, ct.shape[other[0]], 0, ct.shape[other[1]]], origin="upper")
    ax.set_xlabel("ijk"[other[0]]); ax.set_ylabel("ijk"[other[1]]); ax.set_title(f"{a.phase} {a.axis}={idx}")
    ax.grid(color="y", alpha=0.3); ax.set_xticks(range(0, ct.shape[other[0]], 25)); ax.set_yticks(range(0, ct.shape[other[1]], 25))
    ax.tick_params(labelsize=6)
    if a.axis != "k": ax.invert_yaxis()
fig.tight_layout(); p = sub(cfg, "png", f"slice_{a.phase}_{a.axis}{'_'.join(map(str, a.index))}.png"); fig.savefig(p, dpi=60); print(p)
