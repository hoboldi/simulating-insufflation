"""Stage 6: coarse collision surfaces for the exact contact correction (numpy only).

The cost of LinearSolverConstraintCorrection grows with the number of contacts (one solve per contact and a dense
contact matrix), so the collision surfaces must be coarser than the FEM surfaces. The free viscera surface and the
free wall surface are twins: every free interface face exists once per side, with paired nodes. The interface is
therefore decimated ONCE, by half-edge collapses (the kept vertices are original FEM nodes, no new positions), and
the same coarse triangles are used on both sides. The two coarse surfaces are then offset by the initial gap
only and do not start inside each other, although both deviate from the FEM surface by the decimation error.
"""

from __future__ import annotations

import heapq

import numpy as np


def _normals(p, f):
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12), ln[:, 0] / 2


def decimate_subset(points, faces, target_nodes: int, max_normal_deg: float = 50.0, max_dist_mm: float = 4.0):
    """Half-edge collapse of a triangle surface down to about target_nodes. Returns faces (indices into points).
    Boundary nodes (open rim) and non-manifold nodes are kept. A collapse a -> b is refused if a face normal
    turns by more than max_normal_deg, if a's distance to the planes of the new faces exceeds max_dist_mm (the
    accumulated distance is tracked per node), or if the topology would change (link condition)."""
    P = np.asarray(points, float)
    F = {i: tuple(int(v) for v in t) for i, t in enumerate(faces)}
    inc: dict[int, set] = {}
    for i, t in F.items():
        for v in t:
            inc.setdefault(v, set()).add(i)
    ecount: dict[tuple, int] = {}
    for t in F.values():
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (min(a, b), max(a, b))
            ecount[k] = ecount.get(k, 0) + 1
    locked = set()
    for (a, b), c in ecount.items():
        if c != 2:
            locked.update((a, b))
    err = {v: 0.0 for v in inc}  # accumulated deviation carried by the kept node
    cosmax = np.cos(np.radians(max_normal_deg))
    n0, _ = _normals(P, np.asarray(faces))
    fn = {i: n0[i] for i in F}

    def nbrs(v):
        s = set()
        for i in inc[v]:
            s.update(F[i])
        s.discard(v)
        return s

    def cost(a, b):
        """Cost of removing a into b, or None if not allowed."""
        if a in locked:
            return None
        fa = inc[a]
        both = [i for i in fa if b in F[i]]
        if len(both) != 2 or len(nbrs(a) & nbrs(b)) != 2:
            return None
        dev = 0.0
        for i in fa:
            if i in both:
                continue
            t = [b if v == a else v for v in F[i]]
            e1, e2 = P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]
            n = np.cross(e1, e2)
            ln = np.linalg.norm(n)
            emax = max(e1 @ e1, e2 @ e2, (e2 - e1) @ (e2 - e1))
            if ln < 0.15 * emax:  # sliver
                return None
            n = n / ln
            if n @ fn[i] < cosmax:
                return None
            dev = max(dev, abs((P[a] - P[t[0]]) @ n))
        tot = dev + err[a]
        if tot > max_dist_mm:
            return None
        return tot + 0.02 * np.linalg.norm(P[a] - P[b])

    heap = []

    def push(v):
        for w in nbrs(v):
            for a, b in ((v, w), (w, v)):
                c = cost(a, b)
                if c is not None:
                    heapq.heappush(heap, (c, a, b))

    for v in list(inc):
        for w in nbrs(v):
            c = cost(v, w)
            if c is not None:
                heapq.heappush(heap, (c, v, w))
    n_nodes = len(inc)
    while heap and n_nodes > target_nodes:
        c, a, b = heapq.heappop(heap)
        if a not in inc or b not in inc or b not in nbrs(a):
            continue
        c2 = cost(a, b)
        if c2 is None:
            continue
        if c2 > c + 1e-9:
            heapq.heappush(heap, (c2, a, b))
            continue
        ring = nbrs(a)
        dev = c2 - 0.02 * np.linalg.norm(P[a] - P[b])
        for i in list(inc[a]):
            t = F[i]
            for v in t:
                inc[v].discard(i)
            if b in t:
                del F[i], fn[i]
                continue
            t = tuple(b if v == a else v for v in t)
            F[i] = t
            for v in t:
                inc[v].add(i)
        del inc[a]
        n_nodes -= 1
        for v in ring:
            err[v] = max(err[v], dev)
        push(b)
    return np.array([F[i] for i in sorted(F)], np.int64)


def ridge_edges(points, faces, min_deg: float):
    """Inner edges (node pairs) where the surface sticks out by more than min_deg (normals point to the free side).
    A point that slides over such an edge is above no triangle for a moment: Triangle-Point contact loses it."""
    n, _ = _normals(points, faces)
    cen = points[faces].mean(1)
    own: dict[tuple, list] = {}
    for i, f in enumerate(faces):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            own.setdefault((int(min(a, b)), int(max(a, b))), []).append(i)
    out = set()
    for e, t in own.items():
        if len(t) == 2:
            ang = np.degrees(np.arccos(np.clip(n[t[0]] @ n[t[1]], -1, 1)))
            if ang > min_deg and n[t[0]] @ (cen[t[1]] - cen[t[0]]) < 0:
                out.add(e)
    return out


def coarse_pair(points, wall_faces, visc_faces, target_nodes: int, **kw):
    """Decimate the interface once. wall_faces[i] and visc_faces[i] are twins (visc_faces[i] = twin nodes in reversed
    order). Returns wall_faces_c, visc_faces_c, info."""
    w = np.asarray(wall_faces)[:, ::-1]
    v = np.asarray(visc_faces)
    v2w = {}
    for a, b in zip(v.ravel(), w.ravel()):
        assert v2w.setdefault(int(a), int(b)) == int(b), "viscera node with two wall twins"
    vc = decimate_subset(points, v, target_nodes, **kw)
    wc = np.vectorize(v2w.get)(vc)[:, ::-1]
    from insufflation.sim.sofa_scene import closest_on_triangles
    from scipy.spatial import cKDTree
    q = points[np.unique(v)]
    a, b, c = (points[vc[:, k]] for k in range(3))
    k = min(40, len(vc))
    _, J = cKDTree((a + b + c) / 3).query(q, k=k)
    d = np.min([np.linalg.norm(q - closest_on_triangles(q, a[J[:, i]], b[J[:, i]], c[J[:, i]]), axis=1) for i in range(k)], axis=0)
    _, area = _normals(points, v)
    _, area_c = _normals(points, vc)
    info = {"nodes": int(len(np.unique(vc))), "faces": int(len(vc)), "nodes_fem": int(len(q)), "faces_fem": int(len(v)),
            "deviation_mm": {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "max": float(d.max())},
            "area_ratio": float(area_c.sum() / area.sum())}
    return wc, vc, info
