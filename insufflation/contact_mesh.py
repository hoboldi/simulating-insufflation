"""Stage 6: mesh with separate bodies for Bano's contact setup (numpy/scipy only; used by scripts/bano_mesh.py).

Starting point is the conforming CGAL mesh of all regions (no gap in voxel space: CGAL cannot keep a thin gap at
coarse resolution, see the stage 3 notes). Then:

1. relabel_islands: pieces of a body that are joined to the rest of that body only through an edge or a node
   (CGAL labels tets by their centroid, so thin parts give such pieces) get the label of their neighbours. Without
   this, a split leaves tets that hang on an edge and spin away under load (found in case 03, tet 40268).
2. crack_contact: every node on the abdominal-viscera / (wall, diaphragm, thoracic viscera) interface is
   duplicated for the viscera side, except the "tied" nodes (the area around the kidneys, assumption: the
   retroperitoneal organs are attached to the back wall). Rim nodes between tied and free faces stay shared.
   relabel_spikes: tets that poke into the other body (3-4 faces on the interface) or form a fold of the
   viscera surface (two interface faces at one node more than 90 deg apart, at most 3 viscera tets at that node)
   take the label of the other side. Found in the synthetic torso where wall, diaphragm and thorax meet: a single
   viscera tet in that corner, its vertex normal is meaningless and the gap move put the node inside the wall.
   move_weak_tets (key min_tets_per_surface_node of the mesh level): every surface node belongs to at least 3 tets of
   its body; the tets of a node with fewer go to the other side of the surface.
3. inward_gap: free viscera surface nodes move inward by gap_mm (along the vertex normal), so the bodies start
   with a small gap and the contact solver does not see a contact of zero distance everywhere. A move that would
   invert a tet or end inside a wall-side tet is halved, then dropped (that node starts with zero gap).

The output face sets use the names of the tied variant (free_wall, free_abdo, attached_wall, attached_abdo), so
the SOFA driver, the surfaces and the evaluation work unchanged. The thoracic viscera stay tied to the chest wall
and the diaphragm (first version; a deviation from Bano, who separates them too).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

WALL, DIAPHRAGM, ABDO, THORAX = 1, 2, 3, 4
FACES_OF_TET = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # outward if the tet volume is positive


def body_of(lab):
    """Mechanical bodies: 0 = wall + diaphragm + thoracic viscera (tied), 1 = abdominal viscera."""
    return (lab == ABDO).astype(int)


def face_adjacency(tets):
    """(F,3) faces (outward), owner tet, neighbour tet (-1 on the boundary)."""
    f = tets[:, FACES_OF_TET].reshape(-1, 3)
    owner = np.repeat(np.arange(len(tets)), 4)
    key = np.sort(f, axis=1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    other = -np.ones(len(f), np.int64)
    i = np.nonzero(same)[0]
    other[order[i]] = owner[order[i + 1]]
    other[order[i + 1]] = owner[order[i]]
    return f, owner, other


def relabel_islands(tets, lab, max_iter: int = 20):
    """Per body, keep the largest face-connected component; tets of smaller components take the label of the
    neighbour (across a face) they share most faces with. Repeats until nothing changes."""
    lab = lab.copy()
    changed_total = 0
    for _ in range(max_iter):
        f, owner, other = face_adjacency(tets)
        body = body_of(lab)
        inner = other >= 0
        a, b = owner[inner], other[inner]
        same = body[a] == body[b]
        g = coo_matrix((np.ones(int(same.sum())), (a[same], b[same])), shape=(len(tets), len(tets)))
        _, comp = connected_components(g, directed=False)
        keep = np.zeros(len(tets), bool)
        for bd in np.unique(body):
            s = body == bd
            sizes = np.bincount(comp[s])
            keep[s & (comp == np.argmax(sizes))] = True
        move = np.nonzero(~keep)[0]
        if len(move) == 0:
            break
        new = lab.copy()
        for t in move:
            nb = other[owner == t]
            nb = nb[nb >= 0]
            nb = nb[body[nb] != body[t]]
            if len(nb):
                vals, cnt = np.unique(lab[nb], return_counts=True)
                new[t] = vals[np.argmax(cnt)]
        changed = int((new != lab).sum())
        lab = new
        changed_total += changed
        if changed == 0:
            break
    return lab, changed_total


def relabel_skin_contact(tets, lab):
    """Abdominal-viscera tets with a node on the outer boundary become wall: with a thin wall (2 voxels) and larger
    cells, the centroid label can put a viscera tet on the skin, i.e. a hole in the wall. Returns lab, count."""
    f, _, other = face_adjacency(tets)
    outer = np.unique(f[other < 0])
    hit = (lab == ABDO) & np.isin(tets, outer).any(1)
    lab = lab.copy()
    lab[hit] = WALL
    return lab, int(hit.sum())


def relabel_spikes(pts, tets, lab, fold_dot: float = 0.0, max_fold_tets: int = 3, max_iter: int = 20):
    """Relabel tets that poke into the other body and thin folds of the viscera surface (see module docstring).
    Returns lab, number of changed tets."""
    lab = lab.copy()
    total = 0
    for _ in range(max_iter):
        f, owner, other = face_adjacency(tets)
        body = body_of(lab)
        inner = other >= 0
        cross = np.zeros(len(f), bool)
        cross[inner] = body[owner[inner]] != body[other[inner]]
        n_cross = np.bincount(owner[cross], minlength=len(tets))
        move = set(np.nonzero(n_cross >= 3)[0].tolist())
        # folds: interface faces seen from the viscera tet, per node
        vf = cross & (body[owner] == 1)
        F = f[vf]
        if len(F):
            nrm = np.cross(pts[F[:, 1]] - pts[F[:, 0]], pts[F[:, 2]] - pts[F[:, 0]])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            node = F.ravel()
            fid = np.repeat(np.arange(len(F)), 3)
            order = np.argsort(node, kind="stable")
            node, fid = node[order], fid[order]
            starts = np.r_[0, np.nonzero(np.diff(node))[0] + 1, len(node)]
            visc = np.nonzero(body == 1)[0]
            vt_of_node = {}
            for k in range(len(starts) - 1):
                ids = fid[starts[k]:starts[k + 1]]
                if len(ids) < 2:
                    continue
                d = nrm[ids] @ nrm[ids].T
                if d.min() < fold_dot:
                    nd = node[starts[k]]
                    if not vt_of_node:
                        vt_of_node = _tets_of_nodes(tets[visc], visc)
                    vt = vt_of_node.get(int(nd), [])
                    if len(vt) <= max_fold_tets:
                        move.update(vt)
        if not move:
            break
        new = lab.copy()
        for t in move:
            nb = other[owner == t]
            nb = nb[nb >= 0]
            nb = nb[body[nb] != body[t]]
            if len(nb):
                vals, cnt = np.unique(lab[nb], return_counts=True)
                new[t] = vals[np.argmax(cnt)]
        changed = int((new != lab).sum())
        lab = new
        total += changed
        if changed == 0:
            break
    return lab, total


def weak_surface_nodes(tets, lab=None, min_tets: int = 3):
    """Surface nodes that belong to fewer than min_tets tets: these tets hang on one surface point, which can fold
    flat into its own body (case 03, node 10636 with 2 tets). With lab, per body before the split (a face between the
    bodies counts as surface); without lab, on the final mesh (outer boundary only). Returns [(node, tet ids, body)]."""
    f, owner, other = face_adjacency(tets)
    body = np.zeros(len(tets), int) if lab is None else body_of(lab)
    surf = (other < 0) | (body[owner] != body[np.maximum(other, 0)])
    out = []
    for b in np.unique(body):
        ids = np.nonzero(body == b)[0]
        cnt = np.bincount(tets[ids].ravel(), minlength=int(tets.max()) + 1)
        nodes = np.unique(f[surf & (body[owner] == b)])
        nodes = nodes[cnt[nodes] < min_tets]
        hit = ids[np.isin(tets[ids], nodes).any(1)]
        of = _tets_of_nodes(tets[hit], hit)
        out += [(int(n), of[int(n)], int(b)) for n in nodes]
    return out


def move_weak_tets(tets, lab, min_tets: int = 3):
    """One rule for the whole mesh: every surface node belongs to at least min_tets tets of its body. The tets of a node
    with fewer go to the other side of that surface: to the neighbour body, or, on the skin, out of the mesh.
    Returns lab (0 = remove the tet), info."""
    f, owner, other = face_adjacency(tets)
    body, new = body_of(lab), lab.copy()
    info = {"nodes": 0, "to_wall_side": 0, "to_viscera": 0, "removed": 0}
    done = set()
    for n, ts, b in weak_surface_nodes(tets, lab, min_tets):
        info["nodes"] += 1
        rows = np.isin(owner, ts) & (f == n).any(1)
        rows &= (other < 0) | (body[np.maximum(other, 0)] != b)
        nb = other[rows]
        target = 0 if (nb < 0).any() else int(np.bincount(lab[nb]).argmax())
        for t in ts:
            if t in done:
                continue
            done.add(t)
            new[t] = target
            info["removed" if target == 0 else "to_viscera" if target == ABDO else "to_wall_side"] += 1
    return new, info


def _tets_of_nodes(t, ids):
    out = {}
    for row, tid in zip(t, ids):
        for n in row:
            out.setdefault(int(n), []).append(int(tid))
    return out


def points_in_tets(x, tets, q):
    """Boolean per query point: inside any of tets (positions x)."""
    T = x[tets]
    c = T.mean(1)
    r = np.linalg.norm(T - c[:, None], axis=2).max(1)
    tree = cKDTree(c)
    rmax = float(r.max()) if len(r) else 0.0
    hit = np.zeros(len(q), bool)
    for i, cand in enumerate(tree.query_ball_point(q, rmax)):
        for j in cand:
            if np.linalg.norm(q[i] - c[j]) > r[j]:
                continue
            a = T[j, 0]
            M = (T[j, 1:] - a).T
            try:
                lam = np.linalg.solve(M, q[i] - a)
            except np.linalg.LinAlgError:
                continue
            if lam.min() >= -1e-9 and lam.sum() <= 1 + 1e-9:
                hit[i] = True
                break
    return hit


def crack_contact(pts, tets, lab, tied_point_fn, rim_shared: bool = True):
    """Split the abdominal viscera from everything else, except where tied_point_fn(points) is True.
    Returns pts2, tets2, info, faces (same keys as meshing.crack_tied)."""
    f, owner, other = face_adjacency(tets)
    body = body_of(lab)
    itf = (other >= 0) & (lab[owner] == ABDO) & (body[np.maximum(other, 0)] == 0)  # seen from the abdo tet
    fi = f[itf]
    cen = pts[fi].mean(1)
    tied = tied_point_fn(cen)
    free = ~tied
    free_nodes = np.unique(fi[free])
    att_nodes = np.unique(fi[tied])
    dup = np.setdiff1d(free_nodes, att_nodes) if rim_shared else free_nodes
    new_idx = np.arange(len(pts), len(pts) + len(dup))
    remap = np.arange(len(pts))
    remap[dup] = new_idx
    pts2 = np.vstack([pts, pts[dup]])
    tets2 = tets.copy()
    a = lab == ABDO
    tets2[a] = remap[tets[a]]
    outer_nodes = np.unique(f[other < 0])
    info = {"interface_faces": int(itf.sum()), "free_faces": int(free.sum()), "tied_faces": int(tied.sum()),
            "duplicated_nodes": int(len(dup)), "rim_nodes": int(len(np.intersect1d(free_nodes, att_nodes))),
            "split_nodes_on_skin": int(len(np.intersect1d(dup, outer_nodes))),
            "tied_area_cm2": float(_area(pts, fi[tied]) / 100.0), "free_area_cm2": float(_area(pts, fi[free]) / 100.0)}
    faces = {
        "free_wall": fi[free][:, ::-1],          # outward of the wall-side tet: normal points to the viscera
        "free_abdo": remap[fi[free]],            # outward of the viscera tet: normal points to the wall
        "attached_wall": fi[tied][:, ::-1],
        "attached_abdo": remap[fi[tied]],
    }
    return pts2, tets2, info, faces


def _area(p, f):
    if len(f) == 0:
        return 0.0
    return float(np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum() / 2)


def tet_volumes(p, t):
    a, b, c, d = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]], p[t[:, 3]]
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def inward_gap(pts, tets, visc_faces, gap_mm: float, keep_nodes=(), wall_tets=None):
    """Move the nodes of visc_faces (outward of the viscera) inward by gap_mm along the area-weighted vertex normal.
    keep_nodes (rim / tied nodes) do not move. Nodes whose move would invert a tet or end inside one of wall_tets
    move by half, then not at all."""
    pts = pts.copy()
    nodes = np.setdiff1d(np.unique(visc_faces), np.asarray(keep_nodes, int))
    n = np.zeros_like(pts)
    fn = np.cross(pts[visc_faces[:, 1]] - pts[visc_faces[:, 0]], pts[visc_faces[:, 2]] - pts[visc_faces[:, 0]])
    for k in range(3):
        np.add.at(n, visc_faces[:, k], fn)
    nn = n[nodes] / np.maximum(np.linalg.norm(n[nodes], axis=1, keepdims=True), 1e-12)
    v0 = tet_volumes(pts, tets)
    scale = np.ones(len(nodes))
    n_inside = 0
    for _ in range(4):
        trial = pts.copy()
        trial[nodes] -= gap_mm * scale[:, None] * nn
        bad_t = np.nonzero(np.sign(tet_volumes(trial, tets)) != np.sign(v0))[0]
        bad_n = np.isin(nodes, np.unique(tets[bad_t]))
        if wall_tets is not None and len(wall_tets):
            mv = scale > 0
            ins = np.zeros(len(nodes), bool)
            ins[mv] = points_in_tets(trial, wall_tets, trial[nodes[mv]])
            n_inside = int(ins.sum())
            bad_n |= ins
        if not bad_n.any():
            break
        scale[bad_n] = np.where(scale[bad_n] > 0.5, 0.5, 0.0)
    trial = pts.copy()
    trial[nodes] -= gap_mm * scale[:, None] * nn
    return trial, {"gap_mm": gap_mm, "moved_nodes": int(len(nodes)), "reduced_nodes": int((scale < 1).sum()),
                   "zero_gap_nodes": int((scale == 0).sum()), "inside_wall_last_try": n_inside}


def hanging_tets(tets):
    """Tets with all 4 faces on the boundary (share no face with any other tet)."""
    f, owner, other = face_adjacency(tets)
    nb = np.bincount(owner[other < 0], minlength=len(tets))
    return np.nonzero(nb == 4)[0]


def near_points_fn(points_lps: np.ndarray, margin_mm: float):
    """tied_point_fn: True for query points within margin_mm of any of points_lps (e.g. kidney voxels)."""
    tree = cKDTree(points_lps)
    return lambda q: tree.query(q, distance_upper_bound=margin_mm)[0] <= margin_mm
