"""Small evaluation for track A (stage 2). Daria's full evaluation (track B) can replace it.

1. Rigid registration post -> pre on spine and pelvis (bones that insufflation does not move): trimmed ICP.
2. Bano's metric: for every vertex of a simulated surface, distance to the closest point of the ground-truth
   surface (dense point cloud). Mean, SD, quartiles for skin, inner wall surface, abdominal viscera. Reverse
   direction (GT -> simulation) as an extra. Vertices near the scan ends (cut faces) are excluded.
3. Gas volume (simulated vs real) and lift of the front wall.

All coordinates: pre-CT LPS mm. Surfaces are (verts (N,3), faces (M,3)) tuples.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from .bano import Grid

SURFACES = ("skin", "inner_wall", "abdominal_viscera")


# ---------------------------------------------------------------- surfaces from masks


def mask_surface(mask: np.ndarray, grid: Grid, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Marching cubes (0.5 level of a slightly smoothed mask) -> verts in LPS mm, faces. Closed at volume borders."""
    m = np.pad(mask.astype(np.float32), 1)
    m = ndimage.gaussian_filter(m, 0.7)
    v, f, _, _ = measure.marching_cubes(m, 0.5, step_size=step)
    v = (v - 1.0) * grid.spacing + grid.origin
    return v, f


def dense_points(verts, faces, spacing_mm: float = 1.0) -> np.ndarray:
    """Dense point cloud of a surface (vertices + area-proportional samples), like Bano's GT point cloud."""
    tm = trimesh.Trimesh(verts, faces, process=False)
    n = int(tm.area / (spacing_mm ** 2))
    pts = trimesh.sample.sample_surface(tm, max(n, 1), seed=0)[0] if n > 0 else np.empty((0, 3))
    return np.vstack([verts, pts])


# ---------------------------------------------------------------- registration


def bone_points(ct: np.ndarray, body: np.ndarray, grid: Grid, bone_hu: float, spine_halfwidth_mm: float,
                pelvis_zrange=None, pelvis_halfwidth_mm: float = 90.0, mid_x: float | None = None) -> np.ndarray:
    """Spine (bone within spine_halfwidth of the body midline, posterior half) + pelvis (bone in pelvis_zrange,
    posterior half, within pelvis_halfwidth of the midline). Own selection rule (assumption)."""
    bone = (ct > bone_hu) & body
    idx = np.argwhere(bone)
    p = grid.to_lps(idx)
    bi = np.argwhere(body)
    bp = grid.to_lps(bi[:: max(1, len(bi) // 200000)])
    if mid_x is None:  # given for a pig that lies rotated: x of the spine instead of the body midline
        mid_x = np.median(bp[:, 0])
    yc = np.median(bp[:, 1])  # posterior half: y > median body y
    post = p[:, 1] > yc
    spine = post & (np.abs(p[:, 0] - mid_x) < spine_halfwidth_mm)
    sel = spine
    if pelvis_zrange is not None:
        z0, z1 = pelvis_zrange
        pel = post & (p[:, 2] >= z0) & (p[:, 2] <= z1) & (np.abs(p[:, 0] - mid_x) < pelvis_halfwidth_mm)
        sel = sel | pel
    return p[sel]


def rigid_fit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least-squares rigid transform (4x4) mapping points a onto b (Kabsch)."""
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = cb - r @ ca
    return t


def apply(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ t[:3, :3].T + t[:3, 3]


def icp(moving: np.ndarray, fixed: np.ndarray, trim: float = 0.9, iters: int = 60, n_sample: int = 30000,
        init: np.ndarray | None = None, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Trimmed point-to-point ICP. Returns T (moving -> fixed) and residual statistics."""
    rng = np.random.default_rng(seed)
    mv = moving[rng.choice(len(moving), min(n_sample, len(moving)), replace=False)]
    tree = cKDTree(fixed)
    t = np.eye(4) if init is None else init.copy()
    hist = []
    for it in range(iters):
        pm = apply(t, mv)
        d, j = tree.query(pm)
        keep = d <= np.quantile(d, trim)
        dt = rigid_fit(pm[keep], fixed[j[keep]])
        t = dt @ t
        hist.append(float(d[keep].mean()))
        if it > 5 and abs(hist[-2] - hist[-1]) < 1e-3:
            break
    d, _ = tree.query(apply(t, moving))
    stats = {"iterations": len(hist), "mean_mm": float(d.mean()), "median_mm": float(np.median(d)),
             "p90_mm": float(np.percentile(d, 90)), "trimmed_mean_mm": hist[-1], "n_moving": int(len(moving)),
             "n_fixed": int(len(fixed))}
    return t, stats


# ---------------------------------------------------------------- metric


def distance_stats(d: np.ndarray) -> dict:
    if d.size == 0:
        return {"n": 0}
    q = np.percentile(d, [25, 50, 75, 100])
    return {"n": int(d.size), "mean": float(d.mean()), "sd": float(d.std()), "q1": float(q[0]), "q2": float(q[1]),
            "q3": float(q[2]), "max": float(q[3])}


def keep_mask(verts: np.ndarray, zrange) -> np.ndarray:
    return (verts[:, 2] >= zrange[0]) & (verts[:, 2] <= zrange[1])


def compare(sim: dict, gt: dict, zrange) -> dict:
    """sim, gt: name -> (verts, faces). zrange: (zmin, zmax) LPS S range to evaluate (cut ends excluded)."""
    out = {}
    for name in SURFACES:
        if name not in sim or name not in gt:
            continue
        sv, sf = sim[name]
        gv, gf = gt[name]
        gpts = dense_points(gv, gf)
        gpts_in = gpts[keep_mask(gpts, (zrange[0] - 30, zrange[1] + 30))]
        spts = dense_points(sv, sf)
        sv_in = sv[keep_mask(sv, zrange)]
        d_fwd = cKDTree(gpts_in).query(sv_in)[0] if len(sv_in) else np.empty(0)
        g_in = gv[keep_mask(gv, zrange)]
        spts_in = spts[keep_mask(spts, (zrange[0] - 30, zrange[1] + 30))]
        d_rev = cKDTree(spts_in).query(g_in)[0] if len(g_in) else np.empty(0)
        out[name] = {"sim_to_gt": distance_stats(d_fwd), "gt_to_sim": distance_stats(d_rev)}
    return out


def vertex_errors(sim_verts: np.ndarray, gt: tuple) -> np.ndarray:
    gpts = dense_points(*gt)
    return cKDTree(gpts).query(sim_verts)[0]


def closed_volume_ml(verts, faces) -> float:
    tm = trimesh.Trimesh(verts, faces, process=True)
    return abs(float(tm.volume)) / 1000.0


def front_lift(skin_verts: np.ndarray, mid_x: float, zrange, band=(30.0, 60.0), nbins: int = 40) -> np.ndarray:
    """Most anterior skin y (LPS, anterior = smaller y) along z, in two bands left and right of the midline
    (|x - mid| in `band` mm), averaged. The midline itself is avoided: case 03 has a ventral appendage
    (probably the prepuce) that sticks out ~65 mm. Returns (nbins,) array (NaN if empty)."""
    dx = np.abs(skin_verts[:, 0] - mid_x)
    sel = (dx >= band[0]) & (dx <= band[1]) & keep_mask(skin_verts, zrange)
    v = skin_verts[sel]
    side = v[:, 0] > mid_x
    edges = np.linspace(zrange[0], zrange[1], nbins + 1)
    out = np.full(nbins, np.nan)
    for i in range(nbins):
        s = (v[:, 2] >= edges[i]) & (v[:, 2] < edges[i + 1])
        vals = [v[s & side, 1].min() if np.any(s & side) else np.nan, v[s & ~side, 1].min() if np.any(s & ~side) else np.nan]
        out[i] = np.nanmean(vals) if not np.all(np.isnan(vals)) else np.nan
    return out
