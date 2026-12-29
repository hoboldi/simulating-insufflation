"""Rigid post -> pre registration. All point arrays contain LPS millimetres."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

SEED = 413
LEVELS = ((3., 18., 60), (1.5, 8., 80), (0., 4., 100))


def apply(t, points):
    return np.asarray(points) @ t[:3, :3].T + t[:3, 3]


def rigid(source, target):
    """Proper least-squares rotation, with no reflection or scale."""
    a, b = source.mean(0), target.mean(0)
    u, s, vt = np.linalg.svd((source - a).T @ (target - b))
    if s[1] < 1e-8:
        raise ValueError("Degenerate correspondences")
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    t = np.eye(4)
    t[:3, :3] = vt.T @ u.T
    t[:3, 3] = b - t[:3, :3] @ a
    return t


def sample(points, count, seed=SEED):
    if len(points) <= count:
        return points
    return points[np.random.default_rng(seed).choice(len(points), count, replace=False)]


def grid_centres(points, width):
    if not width:
        return points
    _, groups = np.unique(np.floor(points / width), axis=0, return_inverse=True)
    groups = groups.ravel()
    return np.column_stack([np.bincount(groups, x) for x in points.T]) / np.bincount(groups)[:, None]


def icp(moving, fixed, workers=1):
    """Select a near-aligned scanner or median-centred start, then trimmed ICP."""
    for p in (moving, fixed):
        if len(p) < 50 or not np.isfinite(p).all():
            raise ValueError("Insufficient or invalid skeletal points")
    tree = cKDTree(fixed)
    probe = sample(moving, 10000)
    shift = np.median(fixed, 0) - np.median(moving, 0)
    offsets = [np.zeros(3), shift, shift * [1, 1, 0]]
    scores = [float(np.median(tree.query(probe + v, workers=workers)[0])) for v in offsets]
    t = np.eye(4)
    t[:3, 3] = offsets[np.argmin(scores)]
    info = dict(seed=SEED, initial_medians_mm=scores, initial_T=t.tolist(), levels=[])
    for width, gate, limit in LEVELS:
        src = sample(grid_centres(moving, width), 40000)
        dst = grid_centres(fixed, width)
        tree = cKDTree(dst)
        history = []
        for _ in range(limit):
            x = apply(t, src)
            d, j = tree.query(x, workers=workers)
            keep = d <= min(gate, np.quantile(d, .85))
            if keep.sum() < max(30, .35 * len(x)):
                raise ValueError("Insufficient overlap at ICP gate")
            step = rigid(x[keep], dst[j[keep]])
            t = step @ t
            motion = float(np.linalg.norm(apply(step, x) - x, axis=1).mean())
            history.append(dict(retained=int(keep.sum()), mean_before_update_mm=float(d[keep].mean()),
                                update_mm=motion))
            if motion < .001:
                break
        info["levels"].append(dict(grid_mm=width, gate_mm=gate, source_count=len(src),
                                   iterations=len(history), converged=motion < .001, history=history))
    info["converged"] = info["levels"][-1]["converged"]
    return t, info


def skeletal_regions(ct):
    """Estimate a dorsal spinal column and separate caudal bilateral pelvic candidates."""
    if np.any(ct.spacing <= 0):
        raise ValueError("Expected increasing LPS axes")
    stride = np.maximum(1, np.rint(1.25 / ct.spacing).astype(int))
    v = ct.data[tuple(slice(None, None, int(s)) for s in stride)]
    sp = stride * ct.spacing
    # Erode thin table connections before selecting the largest tissue component.
    tissue = ndi.binary_erosion(v > -350, iterations=2)
    labels, n = ndi.label(tissue)
    if not n:
        raise ValueError("No body")
    body = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    del labels, tissue
    bone = body & (v >= 300) & (v < 1800)
    bone = ndi.binary_opening(bone, structure=np.ones((2, 2, 2)))
    centre = np.asarray(ndi.center_of_mass(body))[:2]
    # Persistent dense bone near the dorsal midline across axial slices.
    density = ndi.gaussian_filter(bone.sum(2).astype(float), 10 / sp[:2])
    i, j = np.ogrid[:v.shape[0], :v.shape[1]]
    density[(np.abs(i - centre[0]) * sp[0] > 45) | (j < centre[1])] = 0
    if not density.max():
        raise ValueError("No posterior bone peak")
    axis = np.array(np.unravel_index(density.argmax(), density.shape))
    ijk = np.argwhere(bone & ~ndi.binary_erosion(bone))
    dx, dy = ((ijk[:, :2] - axis) * sp[:2]).T
    spine = (np.abs(dx) <= 23) & (np.abs(dy) <= 38)
    if spine.sum() < 500:
        raise ValueError("Too few spine candidates")
    # Locate bilateral iliac wings in the caudal third, excluding a central buffer.
    k = ijk[:, 2]
    lo, hi = np.percentile(k[spine], [1, 99])
    wings = (np.abs(dx) >= 32) & (np.abs(dx) <= 85) & (dy > -50) & (dy < 30)
    side_counts = [np.bincount(k[wings & side], minlength=v.shape[2]) for side in (dx < 0, dx > 0)]
    profile = ndi.gaussian_filter1d(np.minimum(*side_counts).astype(float), 12 / sp[2])
    profile[int(lo + (hi - lo) / 3) + 1:] = 0
    pelvis = wings & (np.abs(k - profile.argmax()) * sp[2] <= 45)
    if min((pelvis & side).sum() for side in (dx < 0, dx > 0)) < 100:
        raise ValueError("No bilateral pelvic validation candidate")
    return {name: ct.index_to_lps(ijk[mask] * stride) for name, mask in
            (("spine", spine), ("pelvis", pelvis))}


def residuals(pre, post, t, workers=1):
    """Untrimmed nearest-neighbour errors. Reverse queries expose coverage differences."""
    def stats(x, y):
        d = cKDTree(y).query(x, workers=workers)[0]
        return dict(n=len(d), mean=float(d.mean()), median=float(np.median(d)),
                    p95=float(np.percentile(d, 95)))
    result = {}
    for region in ("spine", "pelvis", "combined"):
        def points(group):
            return np.vstack(list(group.values())) if region == "combined" else group[region]
        a, b = points(pre), points(post)
        result[region] = {}
        for stage, x in (("before", b), ("after", apply(t, b))):
            result[region][stage] = dict(forward=stats(x, a), reverse=stats(a, x))
    return result
