"""Stage 6: mesh with separate bodies for Bano's contact setup (numpy/scipy only; used by scripts/bano_mesh.py).

Starting point is the conforming CGAL mesh of all regions (no gap in voxel space: CGAL cannot keep a thin gap at
coarse resolution, see the stage 3 notes). Then:

1. relabel_islands: pieces of a body that are joined to the rest of that body only through an edge or a node
   (CGAL labels tets by their centroid, so thin parts give such pieces) get the label of their neighbours. Without
   this, a split leaves tets that hang on an edge and spin away under load (found in case 03, tet 40268).
2. crack_contact: every node on the abdominal-viscera / (wall, diaphragm, thoracic viscera) interface is
   duplicated for the viscera side, except the "tied" nodes (the area around the kidneys, assumption: the
   retroperitoneal organs are attached to the back wall). Rim nodes between tied and free faces stay shared.
3. inward_gap: free viscera surface nodes move inward by gap_mm (along the vertex normal), so the bodies start
   with a small gap and the contact solver does not see a contact of zero distance everywhere.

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


def inward_gap(pts, tets, visc_faces, gap_mm: float, keep_nodes=()):
    """Move the nodes of visc_faces (outward of the viscera) inward by gap_mm along the area-weighted vertex normal.
    keep_nodes (rim / tied nodes) do not move. Nodes whose move would invert a tet move by half, then not at all."""
    pts = pts.copy()
    nodes = np.setdiff1d(np.unique(visc_faces), np.asarray(keep_nodes, int))
    n = np.zeros_like(pts)
    fn = np.cross(pts[visc_faces[:, 1]] - pts[visc_faces[:, 0]], pts[visc_faces[:, 2]] - pts[visc_faces[:, 0]])
    for k in range(3):
        np.add.at(n, visc_faces[:, k], fn)
    nn = n[nodes] / np.maximum(np.linalg.norm(n[nodes], axis=1, keepdims=True), 1e-12)
    v0 = tet_volumes(pts, tets)
    scale = np.ones(len(nodes))
    for _ in range(3):
        trial = pts.copy()
        trial[nodes] -= gap_mm * scale[:, None] * nn
        bad_t = np.nonzero(np.sign(tet_volumes(trial, tets)) != np.sign(v0))[0]
        if len(bad_t) == 0:
            return trial, {"gap_mm": gap_mm, "moved_nodes": int(len(nodes)), "reduced_nodes": int((scale < 1).sum())}
        bad_n = np.isin(nodes, np.unique(tets[bad_t]))
        scale[bad_n] *= 0.5 if scale[bad_n].min() > 0.5 else 0.0
    trial = pts.copy()
    trial[nodes] -= gap_mm * scale[:, None] * nn
    return trial, {"gap_mm": gap_mm, "moved_nodes": int(len(nodes)), "reduced_nodes": int((scale < 1).sum())}


def hanging_tets(tets):
    """Tets with all 4 faces on the boundary (share no face with any other tet)."""
    f, owner, other = face_adjacency(tets)
    nb = np.bincount(owner[other < 0], minlength=len(tets))
    return np.nonzero(nb == 4)[0]


def near_points_fn(points_lps: np.ndarray, margin_mm: float):
    """tied_point_fn: True for query points within margin_mm of any of points_lps (e.g. kidney voxels)."""
    tree = cKDTree(points_lps)
    return lambda q: tree.query(q, distance_upper_bound=margin_mm)[0] <= margin_mm
