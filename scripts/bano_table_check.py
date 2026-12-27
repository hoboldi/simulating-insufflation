"""Check on the pre CT: gravity points towards the CT table, and the fixed skin strip lies where the pig touches the table.

    .venv/bin/python scripts/bano_table_check.py --config configs/bano_case10.yaml --mesh contact_coarse_smooth4_iw
Writes <out_dir>/check/table_contact_<mesh>.png and .json; exit code 1 if the check fails. Limits [A], fixed before looking at case 10:
1. angle between gravity and the table normal (plane through the table top seen in the CT) at most 5 deg, and the table is
   on the gravity side of the body;
2. the fixed nodes lie on the table: median gap to the table top at most sim.fixed_strip_mm (8 mm);
3. per z slice the strip is where the skin is closest to the table: mean distance (left-right) between the centre of the strip
   and the centre of the contact area in the CT (skin within 8 mm of its closest point to the table) at most 20 mm.
The distance from the strip to the spine is reported for information.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, load_work, out_dir, save_json, sub  # noqa: E402
from insufflation.sim.sofa_scene import fixed_strip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--mesh", default="contact_coarse_smooth4_iw")
a = ap.parse_args()
cfg = load_config(a.config)
gd, strip = np.array(cfg["sim"]["gravity_dir"], float), float(cfg["sim"]["fixed_strip_mm"])
w = load_work(cfg, "pre")
g, body, table = w["grid"], w["body"], w["table"]
m = np.load(out_dir(cfg) / "mesh" / f"{a.mesh}.npz")
p = m["points"]
fix = p[fixed_strip(p, m["surf_skin"], gd, strip)]

# table top: the board under the pig, found in the CT itself (HU of wood between -800 and -350 over at least 14 mm along y).
# The table mask of the work grid is not used: it holds only pieces of the board (its first plane was up to 25 mm too deep).
ct = ndi.uniform_filter(w["ct"].astype(np.float32), (5, 1, 5))
wood = (ct > -800) & (ct < -350) & ~ndi.binary_dilation(body, iterations=2)
wood = ndi.binary_opening(wood, np.ones((1, int(np.ceil(14 / g.spacing[1])), 1), bool))
lab, n = ndi.label(wood)
big = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
ys = g.origin[1] + np.arange(g.shape[1]) * g.spacing[1]
has = big.any(1)
top = np.where(has, ys[np.argmax(big, 1)], np.nan)
X, Z = np.meshgrid(g.origin[0] + np.arange(g.shape[0]) * g.spacing[0], g.origin[2] + np.arange(g.shape[2]) * g.spacing[2], indexing="ij")
s = has & (Z > fix[:, 2].min()) & (Z < fix[:, 2].max())
A, y = np.c_[X[s], Z[s], np.ones(s.sum())], top[s]
ok = np.ones(len(y), bool)
for _ in range(10):
    c = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
    r = np.abs(A @ c - y)
    ok = r <= max(np.percentile(r, 80), 2.0)
nrm = np.array([-c[0], 1.0, -c[1]])
nrm /= np.linalg.norm(nrm)  # points away from the pig
angle = float(np.degrees(np.arccos(np.clip(nrm @ gd, -1, 1))))
bc = g.to_lps(np.argwhere(body)[::50].mean(0))
side = float(c @ [bc[0], bc[2], 1] - bc[1])  # > 0: table on the +y side of the body centroid
gap = c[0] * fix[:, 0] + c[1] * fix[:, 2] + c[2] - fix[:, 1]

# per slice: contact area in the CT, strip of the mesh, spine
back = np.where(body.any(1), ys[g.shape[1] - 1 - np.argmax(body[:, ::-1], 1)], np.nan)
bone = (w["ct"] > 300) & body
rows = []
for k in range(g.shape[2]):
    z = g.origin[2] + k * g.spacing[2]
    q = fix[np.abs(fix[:, 2] - z) < 5]
    d = c[0] * X[:, k] + c[1] * z + c[2] - back[:, k]
    if len(q) < 1 or not np.isfinite(d).any():
        continue
    con = X[d <= np.nanmin(d) + strip, k]
    b = ndi.uniform_filter(bone[:, :, k].astype(float), 9)  # spine: densest bone in the back half
    b[:, : int((np.nonzero(body[:, :, k].any(0))[0].mean()))] = 0
    sx = X[np.unravel_index(np.argmax(b), b.shape)[0], k]
    rows.append((z, float((q[:, 0].min() + q[:, 0].max()) / 2), float((con.min() + con.max()) / 2), float(sx), float(np.nanmin(d))))
R = np.array(rows)
res = {"mesh": a.mesh, "table_columns_used": int(ok.sum()), "table_columns": int(len(y)), "table_plane_residual_mm": {"median": float(np.median(r)), "p90": float(np.percentile(r, 90))}, "gravity_dir": gd, "table_normal": nrm, "angle_deg": angle, "table_is_on_gravity_side": bool(side * gd[1] > 0),
       "fixed_nodes": len(fix), "gap_strip_to_table_mm": {"median": float(np.median(gap)), "p90": float(np.percentile(gap, 90)), "max": float(gap.max())},
       "strip_to_contact_centre_mm": {"mean": float(np.abs(R[:, 1] - R[:, 2]).mean()), "max": float(np.abs(R[:, 1] - R[:, 2]).max())},
       "strip_to_spine_mm": {"mean": float(np.abs(R[:, 1] - R[:, 3]).mean())}, "contact_to_spine_mm": {"mean": float(np.abs(R[:, 2] - R[:, 3]).mean())}}
bad = []
if angle > 5 or not res["table_is_on_gravity_side"]:
    bad.append("gravity does not point towards the table")
if res["gap_strip_to_table_mm"]["median"] > strip:
    bad.append("the fixed strip does not lie on the table")
if res["strip_to_contact_centre_mm"]["mean"] > 20:
    bad.append("the fixed strip is not where the pig touches the table")
res["result"] = bad or "passed"
save_json(sub(cfg, "check", f"table_contact_{a.mesh}.json"), res)

zs = np.quantile(fix[:, 2], [0.15, 0.38, 0.62, 0.85])
fig = plt.figure(figsize=(17, 9), constrained_layout=True)
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.8])
for i, z in enumerate(zs):
    ax = fig.add_subplot(gs[i // 2, i % 2])
    k = int(round((z - g.origin[2]) / g.spacing[2]))
    e = [X[0, 0], X[-1, 0], ys[-1], ys[0]]
    ax.imshow(w["ct"][:, :, k].T, cmap="gray", vmin=-1000, vmax=400, extent=e, aspect="equal")
    ax.plot(X[:, k], c[0] * X[:, k] + c[1] * z + c[2], color="#4aa3ff", lw=1.2, label="table top (board in the CT)")
    q = fix[np.abs(fix[:, 2] - z) < 6]
    ax.plot(q[:, 0], q[:, 1], "o", color="#ff3b30", ms=6, label="fixed skin nodes")
    r0 = R[np.argmin(np.abs(R[:, 0] - z))]
    yb = np.nonzero(body[:, :, k].any(0))[0]
    y1 = ys[yb[-1]]
    ax.plot([r0[3]], [y1 - 55], "+", color="#ffd60a", ms=16, mew=2.5, label="spine")
    ax.annotate("", xy=(X[0, 0] + 45, y1 - 10), xytext=(X[0, 0] + 45, y1 - 100), arrowprops=dict(arrowstyle="-|>", color="#34c759", lw=3))
    ax.text(X[0, 0] + 52, y1 - 60, "gravity", color="#34c759", fontsize=11)
    ax.set_xlim(X[0, 0] + 20, X[-1, 0] - 20)
    ax.set_ylim(y1 + 45, ys[yb[0]] - 15)
    ax.set_title(f"axial, z = {z:.0f} mm", fontsize=11)
    ax.set_xlabel("x (mm), patient left on the right")
    if i == 0:
        ax.legend(loc="upper right", fontsize=9)
ax = fig.add_subplot(gs[:, 2])
ax.scatter(fix[:, 0], fix[:, 2], s=14, color="#ff3b30", label="fixed skin nodes")
ax.plot(R[:, 2], R[:, 0], color="#1f6fd1", lw=2, label="centre of the contact area in the CT")
ax.plot(R[:, 3], R[:, 0], ".", color="#c9a400", ms=5, label="spine")
ax.set_xlim(X[0, 0], X[-1, 0])
ax.set_aspect("equal")
ax.set_xlabel("x (mm)")
ax.set_ylabel("z (mm), head on top")
ax.set_title("seen along gravity", fontsize=11)
ax.legend(fontsize=9, loc="upper left")
fig.suptitle(f"{cfg['case']}: {'PASSED' if not bad else 'FAILED: ' + '; '.join(bad)}. Gravity to table normal {angle:.1f} deg, "
             f"strip to table {np.median(gap):.1f} mm (median), strip to contact centre {np.abs(R[:, 1] - R[:, 2]).mean():.0f} mm, "
             f"strip to spine {np.abs(R[:, 1] - R[:, 3]).mean():.0f} mm", fontsize=12)
fig.savefig(sub(cfg, "check", f"table_contact_{a.mesh}.png"), dpi=80)
print({k: v for k, v in res.items()})
sys.exit(1 if bad else 0)
