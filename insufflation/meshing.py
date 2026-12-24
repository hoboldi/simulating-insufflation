"""Stage 3 of the Bano chain: tetrahedral meshes with CGAL (pygalmesh), like Bano 2012.

Runs in the conda env `mesh` (pygalmesh, numpy, scipy, trimesh). Input: region label volume (stage 1).

Two variants from the same regions (labels 1 wall, 2 diaphragm, 3 abdominal viscera, 4 thoracic viscera):
  separate  Bano: wall + diaphragm one mesh (two materials); abdominal and thoracic viscera one mesh each,
            separated from the wall by a gap of one voxel of the mesh grid (contact needed)
  tied      fallback (NOT Bano): one conforming mesh. The abdominal viscera stay attached to the posterior
            part of the wall; a one-voxel slit separates them from the front/side wall and the diaphragm.
            The thoracic viscera are attached to wall and diaphragm. No contact needed.
In both, CGAL meshes all labels at once; tets are then split by label.
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager

import numpy as np
from scipy import ndimage
from insufflation.bano import largest_face_component

WALL, DIAPHRAGM, ABDO, THORAX = 1, 2, 3, 4
FACES_OF_TET = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # outward for a positively oriented tet


@contextmanager
def redirect_fd(path):
    """Redirect C/C++ stdout+stderr (CGAL prints megabytes) to a file."""
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    s1, s2 = os.dup(1), os.dup(2)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(s1, 1)
        os.dup2(s2, 2)
        os.close(fd)
        os.close(s1)
        os.close(s2)


def resample_labels(labels: np.ndarray, spacing, origin, voxel_mm: float, zrange=None):
    """Resample a label volume to an isotropic grid. Nearest neighbour, except the thin diaphragm, which is kept
    wherever its linear-interpolated share is >= 0.3 (so it stays closed). Returns (labels, origin)."""
    spacing = np.asarray(spacing, float)
    origin = np.asarray(origin, float)
    lo = origin.copy()
    hi = origin + (np.array(labels.shape) - 1) * spacing
    if zrange is not None:
        lo[2], hi[2] = max(lo[2], zrange[0]), min(hi[2], zrange[1])
    n = np.floor((hi - lo) / voxel_mm).astype(int) + 1
    axes = [lo[a] + np.arange(n[a]) * voxel_mm for a in range(3)]
    idx = [(axes[a] - origin[a]) / spacing[a] for a in range(3)]
    grid = np.meshgrid(*idx, indexing="ij")
    coords = np.stack([g.ravel() for g in grid])
    out = ndimage.map_coordinates(labels, coords, order=0).reshape(n).astype(np.uint8)
    d = ndimage.map_coordinates((labels == DIAPHRAGM).astype(np.float32), coords, order=1).reshape(n)
    out[(d >= 0.3) & (out > 0)] = DIAPHRAGM
    return out, lo


def smooth_labels(vol: np.ndarray, sigma_vox: float) -> np.ndarray:
    """Smooth region boundaries: Gaussian of each label's indicator, then argmax (background included). Removes
    creases of the cavity surface that produced flat tets under pressure. The diaphragm keeps its voxels where its
    smoothed share is >= 0.45 (thin sheet), so it stays closed."""
    if sigma_vox <= 0:
        return vol
    labs = [0, WALL, DIAPHRAGM, ABDO, THORAX]
    sm = np.stack([ndimage.gaussian_filter((vol == L).astype(np.float32), sigma_vox) for L in labs])
    out = np.asarray(labs, np.uint8)[np.argmax(sm, axis=0)]
    keep_d = (sm[2] >= 0.45) & (out > 0)
    out[keep_d] = DIAPHRAGM
    return out


def remove_skin_protrusions(vol: np.ndarray, radius_vox: int) -> tuple[np.ndarray, int]:
    """Morphological opening of the body: removes thin skin appendages (case 03: teats, which inverted under the
    stretch of 12 mmHg). Only wall voxels are removed. Returns (volume, removed voxels)."""
    if radius_vox <= 0:
        return vol, 0
    r = radius_vox
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    ball = (g ** 2).sum(0) <= r * r
    body = vol > 0
    opened = ndimage.binary_opening(np.pad(body, r + 1), ball)[r + 1:-r - 1, r + 1:-r - 1, r + 1:-r - 1]
    rem = body & ~opened & (vol == WALL)
    # keep the crop planes intact (opening would erode the cut ends)
    rem[:, :, : r + 1] = False
    rem[:, :, -r - 1:] = False
    out = vol.copy()
    out[rem] = 0
    # keep only the largest body component
    lab, n = ndimage.label(out > 0)
    if n > 1:
        big = 1 + np.argmax(np.bincount(lab.ravel())[1:])
        out[(lab != big) & (lab > 0)] = 0
    return out, int((vol > 0).sum() - (out > 0).sum())


def make_slits(vol: np.ndarray, variant: str, attach_posterior: bool = True) -> np.ndarray:
    """Turn a one-voxel layer of the viscera blocks into background (= gas gap / slit). Axis 1 is posterior (+P)."""
    v = vol.copy()
    st = ndimage.generate_binary_structure(3, 1)
    # the wall must be at least 2 voxels thick, otherwise a slit next to it opens to the outside
    body = ndimage.binary_fill_holes(v > 0)
    v[body & (v == 0)] = WALL  # enclosed background voxels
    shell = body & ~ndimage.binary_erosion(body, np.ones((3, 3, 3), bool), iterations=2)
    v[shell & (v != WALL)] = WALL
    wallish = (v == WALL) | (v == DIAPHRAGM)
    if variant == "separate":
        for lab in (ABDO, THORAX):
            m = v == lab
            border = m & ndimage.binary_dilation(wallish | ((v > 0) & ~m) | (v == 0), st)
            v[border] = 0
        return v
    if variant == "tied":
        return v  # slit is made by cutting the mesh (crack_tied), not in voxel space
    if variant == "tied_voxel":
        m = v == ABDO
        border = m & ndimage.binary_dilation(wallish, st)
        if attach_posterior:
            # attached = posterior half of the block, per axial slice (y above the slice centroid of the block)
            yy = np.arange(v.shape[1])[None, :, None]
            cnt = m.sum(axis=(0, 1))
            ysum = (m * yy).sum(axis=(0, 1))
            yc = np.where(cnt > 0, ysum / np.maximum(cnt, 1), 0)[None, None, :]
            near_diaph = ndimage.binary_dilation(v == DIAPHRAGM, st, iterations=2)
            free = (yy < yc) | near_diaph
            border &= free
        v[border] = 0
        return v
    raise ValueError(variant)


def tet_volumes(p, t):
    a, b, c, d = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]], p[t[:, 3]]
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def run_cgal(vol: np.ndarray, voxel_mm: float, params: dict, log_path: str):
    import pygalmesh

    cell = params["max_cell_circumradius"]
    if params.get("wall_cell_circumradius"):  # smaller cells in wall + diaphragm (bending through the thickness)
        cell = {WALL: params["wall_cell_circumradius"], DIAPHRAGM: params["wall_cell_circumradius"],
                ABDO: cell, THORAX: cell, "default": cell}
    with redirect_fd(log_path):
        mesh = pygalmesh.generate_from_array(
            vol, [voxel_mm] * 3,
            max_cell_circumradius=cell,
            max_facet_distance=params["max_facet_distance"],
            max_radius_surface_delaunay_ball=params.get("max_radius_surface_delaunay_ball", 0.0),
            max_circumradius_edge_ratio=params.get("max_circumradius_edge_ratio", 2.0),
            min_facet_angle=params.get("min_facet_angle", 25.0),
            verbose=False, seed=0,
        )
    pts = np.asarray(mesh.points, float)
    tets = np.asarray(mesh.get_cells_type("tetra"), np.int64)
    return pts, tets


def label_tets(pts, tets, vol, voxel_mm, origin):
    """Label of each tet = label of the voxel at its centroid. pygalmesh renumbers labels, so its refs are not used.
    Voxel centres sit at origin + index * voxel_mm; CGAL puts voxel i at i * voxel_mm (calibrated below)."""
    cen = pts[tets].mean(1) / voxel_mm
    idx = np.clip(np.round(cen).astype(int), 0, np.array(vol.shape) - 1)
    lab = vol[idx[:, 0], idx[:, 1], idx[:, 2]]
    # centroid on a background voxel (slit / boundary): take the most common non-zero neighbour
    bad = np.nonzero(lab == 0)[0]
    for i in bad:
        c = idx[i]
        sl = tuple(slice(max(x - 1, 0), x + 2) for x in c)
        nb = vol[sl]
        nb = nb[nb > 0]
        lab[i] = np.bincount(nb).argmax() if nb.size else 0
    return lab


def clean(pts, tets, lab):
    keep = lab > 0
    tets, lab = tets[keep], lab[keep]
    used = np.unique(tets)
    remap = -np.ones(len(pts), np.int64)
    remap[used] = np.arange(len(used))
    pts = pts[used]
    tets = remap[tets]
    vol = tet_volumes(pts, tets)
    neg = vol < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]  # swap two vertices
    return pts, tets, lab, int(neg.sum())


def faces_of(tets):
    f = tets[:, FACES_OF_TET].reshape(-1, 3)
    owner = np.repeat(np.arange(len(tets)), 4)
    return f, owner


def boundary_and_interfaces(tets, lab):
    """Returns (faces (F,3) oriented outward of their owner tet, owner tet, other tet or -1)."""
    f, owner = faces_of(tets)
    key = np.sort(f, axis=1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    other = -np.ones(len(f), np.int64)
    i = np.nonzero(same)[0]
    other[order[i]] = owner[order[i + 1]]
    other[order[i + 1]] = owner[order[i]]
    return f, owner, other


def face_components(faces):
    """Connected components of a triangle set (sharing vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = int(faces.max()) + 1 if len(faces) else 0
    r = np.repeat(np.arange(len(faces)), 3)
    c = faces.ravel()
    m = coo_matrix((np.ones(len(r)), (r, c + len(faces))), shape=(len(faces) + n, len(faces) + n))
    _, cc = connected_components(m, directed=False)
    return cc[: len(faces)]


def crack_tied(pts, tets, lab, near_diaphragm_mm: float = 10.0):
    """Zero-thickness slit: duplicate the nodes on the FREE abdominal-viscera / wall interface, so the viscera
    separate from the wall there. Free = interface faces whose centroid is anterior of the block's centroid in that
    axial slice (y < y_c(z), LPS: anterior = smaller y), or that are within near_diaphragm_mm of the diaphragm.
    The posterior part stays attached (shared nodes). Rim nodes (on both free and attached faces) stay shared.
    Own fallback design (assumption), not Bano."""
    f, owner, other = boundary_and_interfaces(tets, lab)
    lo, lt = lab[owner], np.where(other >= 0, lab[np.maximum(other, 0)], 0)
    wallish = lambda x: (x == WALL) | (x == DIAPHRAGM)  # noqa: E731
    itf = (lo == ABDO) & wallish(lt) & (other >= 0)  # each abdo-wall face once, seen from the abdo tet
    fi = f[itf]
    cen = pts[fi].mean(1)
    # slice centroid y of the abdominal block (bins of 10 mm along z)
    ac = pts[tets[lab == ABDO]].mean(1)
    edges = np.arange(ac[:, 2].min() - 10, ac[:, 2].max() + 20, 10.0)
    b_a = np.clip(np.digitize(ac[:, 2], edges) - 1, 0, len(edges) - 2)
    yc = np.array([ac[b_a == i, 1].mean() if np.any(b_a == i) else np.nan for i in range(len(edges) - 1)])
    yc = np.where(np.isnan(yc), np.nanmean(yc), yc)
    b_f = np.clip(np.digitize(cen[:, 2], edges) - 1, 0, len(edges) - 2)
    dn = pts[np.unique(tets[lab == DIAPHRAGM])]
    from scipy.spatial import cKDTree

    near_d = cKDTree(dn).query(cen)[0] < near_diaphragm_mm if len(dn) else np.zeros(len(cen), bool)
    wall_side_label = lt[itf]
    free = (cen[:, 1] < yc[b_f]) | near_d | (wall_side_label == DIAPHRAGM)
    free_nodes = np.unique(fi[free])
    att_nodes = np.unique(fi[~free])
    dup = np.setdiff1d(free_nodes, att_nodes)
    # never split nodes that lie on the outer boundary (where the coarse mesh lets the viscera touch the skin);
    # they stay shared, i.e. the slit is pinned there
    outer_nodes = np.unique(f[other < 0])
    on_outer = np.intersect1d(dup, outer_nodes)  # reported only; these are split as well
    new_idx = np.arange(len(pts), len(pts) + len(dup))
    remap = np.arange(len(pts))
    remap[dup] = new_idx
    pts2 = np.vstack([pts, pts[dup]])
    tets2 = tets.copy()
    a = lab == ABDO
    tets2[a] = remap[tets[a]]
    info = {"interface_faces": int(itf.sum()), "free_faces": int(free.sum()), "duplicated_nodes": int(len(dup)),
            "rim_nodes": int(len(np.intersect1d(free_nodes, att_nodes))), "split_nodes_on_skin": int(len(on_outer))}
    faces = {
        "free_wall": fi[free][:, ::-1],          # outward of the wall tet: normal points into the slit (gas)
        "free_abdo": remap[fi[free]],            # outward of the viscera tet
        "attached_wall": fi[~free][:, ::-1],     # wall side of the attached interface
        "attached_abdo": remap[fi[~free]],
    }
    return pts2, tets2, info, faces


def build_mesh(vol: np.ndarray, origin, voxel_mm: float, params: dict, log_path: str, variant: str) -> dict:
    pts, tets = run_cgal(vol, voxel_mm, params, log_path)
    lab = label_tets(pts, tets, vol, voxel_mm, origin)
    pts, tets, lab, n_flipped = clean(pts, tets, lab)
    pts = pts + np.asarray(origin)  # CGAL voxel i at i * voxel_mm -> LPS (checked by the volume/bbox test)
    crack, crack_faces = None, None
    n_relab, n_spike, n_skin = 0, 0, 0
    weak = {"nodes": 0, "to_wall_side": 0, "to_viscera": 0, "removed": 0}
    min_tets = int(params.get("min_tets_per_surface_node", 0))
    if variant == "contact" or (variant == "tied" and min_tets):  # with min_tets both variants get the same labels
        from insufflation import contact_mesh as C

        for _ in range(40 if min_tets else 10):  # repeat until no rule changes anything
            a3, a4 = 0, 0
            if params.get("enforce_wall"):
                lab, a3 = C.relabel_skin_contact(tets, lab)
                n_skin += a3
            lab, a1 = C.relabel_islands(tets, lab)
            lab, a2 = C.relabel_spikes(pts, tets, lab)
            n_relab, n_spike = n_relab + a1, n_spike + a2
            if min_tets and a1 == 0 and a2 == 0 and a3 == 0:
                lab, wi = C.move_weak_tets(tets, lab, min_tets)
                a4 = wi["nodes"]
                weak = {k: weak[k] + wi[k] for k in weak}
                if wi["removed"]:
                    pts, tets, lab, _ = clean(pts, tets, lab)
            if a1 == 0 and a2 == 0 and a3 == 0 and a4 == 0:
                break
    if variant == "tied":
        pts, tets, crack, crack_faces = crack_tied(pts, tets, lab)
    elif variant == "contact":  # stage 6: separate bodies (see insufflation/contact_mesh.py)
        tied_fn = params["_tied_fn"](pts, tets, lab)
        pts, tets, crack, crack_faces = C.crack_contact(pts, tets, lab, tied_fn)
        crack["relabelled_tets"] = n_relab
        crack["spike_tets"] = n_spike
        crack["skin_contact_tets"] = n_skin
        keep = np.intersect1d(np.unique(crack_faces["free_abdo"]),
                              np.unique(np.concatenate([crack_faces["attached_abdo"].ravel(),
                                                        crack_faces["free_wall"].ravel()])))
        pts, gap_info = C.inward_gap(pts, tets, crack_faces["free_abdo"], float(params.get("contact_gap_mm", 1.0)),
                                     keep_nodes=keep, wall_tets=tets[C.body_of(lab) == 0])
        crack["gap"] = gap_info
        crack["hanging_tets"] = int(len(C.hanging_tets(tets)))
    if min_tets:
        crack["moved_weak_tets"] = weak
        crack["weak_surface_nodes_left"] = len(C.weak_surface_nodes(tets, None, min_tets))
    f, owner, other = boundary_and_interfaces(tets, lab)
    bnd = other < 0
    out = {"points": pts, "tets": tets, "tet_label": lab, "n_flipped": n_flipped, "variant": variant,
           "voxel_mm": voxel_mm, "crack": crack, "crack_faces": crack_faces}
    # boundary components
    bf, bo = f[bnd], owner[bnd]
    comp = face_components(bf)
    ncomp = int(comp.max()) + 1 if len(comp) else 0
    info = []
    for c in range(ncomp):
        s = comp == c
        v = pts[np.unique(bf[s])]
        labs = np.bincount(lab[bo[s]], minlength=5)
        info.append({"faces": int(s.sum()), "bbox_size": (v.max(0) - v.min(0)).tolist(),
                     "owner_labels": labs.tolist()})
    out["bnd_faces"], out["bnd_owner"], out["bnd_comp"] = bf, bo, comp
    # interface faces (each once: owner label < other label)
    itf = (other >= 0) & (lab[owner] != lab[np.maximum(other, 0)])
    itf &= lab[owner] < lab[np.maximum(other, 0)]
    out["itf_faces"], out["itf_owner"], out["itf_other"] = f[itf], owner[itf], other[itf]
    out["components"] = info
    return out


def surfaces(m: dict, zcut) -> dict:
    """Named surfaces (faces into m['points']):
    skin          outer boundary (largest component), without cut faces at the crop planes
    cut           the cut faces at the crop planes
    pressure      wall/diaphragm faces that bound the abdominal gas slit (outward normal of the wall tet points
                  into the gas)
    inner_wall    boundary of the abdominal cavity (abdominal viscera + gas slit) on the wall side
    abdominal_viscera  boundary of the abdominal viscera tets
    thoracic_viscera   boundary of the thoracic viscera tets
    """
    p, lab = m["points"], m["tet_label"]
    bf, bo, comp = m["bnd_faces"], m["bnd_owner"], m["bnd_comp"]
    sizes = [np.prod(np.asarray(c["bbox_size"]) + 1) for c in m["components"]]
    outer = int(np.argmax(sizes))
    zf = p[bf][:, :, 2]
    tol = 0.5 * m["voxel_mm"]
    is_cut = np.all(zf <= zcut[0] + tol, axis=1) | np.all(zf >= zcut[1] - tol, axis=1)
    skin = (comp == outer) & ~is_cut
    lb = lab[bo]
    wallish = (lb == WALL) | (lb == DIAPHRAGM)
    # cavities adjacent to the abdominal viscera: components that contain abdo-owned faces or (separate) the cavity
    # of the wall that encloses the abdominal block
    out = {"skin": bf[skin], "cut": bf[comp == outer & is_cut] if False else bf[(comp == outer) & is_cut]}
    abdo_comp = set(np.unique(comp[lb == ABDO]).tolist())
    thor_comp = set(np.unique(comp[lb == THORAX]).tolist())
    if m["variant"] in ("tied", "contact"):
        cf = m["crack_faces"]
        crack_set = set(map(tuple, np.sort(np.vstack([cf["free_wall"], cf["free_abdo"]]), 1).tolist()))
        is_crack = np.array([tuple(x) in crack_set for x in np.sort(bf, 1).tolist()])
        skin = skin & ~is_crack
        out["skin"] = largest_face_component(bf[skin])  # drops unclassified crack remnants
        out["cut"] = bf[~is_crack & is_cut]
        out["pressure"] = cf["free_wall"]
        out["inner_wall"] = np.vstack([cf["free_wall"], cf["attached_wall"]])
        out["abdominal_viscera"] = np.vstack([cf["free_abdo"], cf["attached_abdo"]])
        itf, io, ioth = m["itf_faces"], m["itf_owner"], m["itf_other"]
        la, lo_ = lab[io], lab[ioth]
        thor_itf = (lo_ == THORAX) | (la == THORAX)
        out["thoracic_viscera"] = itf[thor_itf]
    else:
        # separate: the wall's cavity components; the one nearest the abdominal block is the abdominal cavity
        cen_a = p[np.unique(bf[lb == ABDO])].mean(0)
        cen_t = p[np.unique(bf[lb == THORAX])].mean(0) if (lb == THORAX).any() else None
        wall_comps = [c for c in np.unique(comp[wallish]) if c != outer]
        def dist(c, cen):
            return np.linalg.norm(p[np.unique(bf[(comp == c)])].mean(0) - cen)
        ca = min(wall_comps, key=lambda c: dist(c, cen_a))
        out["pressure"] = bf[(comp == ca) & wallish]
        out["inner_wall"] = out["pressure"]
        out["abdominal_viscera"] = bf[lb == ABDO]
        out["thoracic_viscera"] = bf[lb == THORAX]
        if cen_t is not None:
            ct_ = min([c for c in wall_comps if c != ca] or [ca], key=lambda c: dist(c, cen_t))
            out["thoracic_cavity"] = bf[(comp == ct_) & wallish]
    return out


def synthetic_torso(voxel_mm: float = 4.0):
    """Ellipsoid torso with the same regions, for regression tests (own design).
    Body 300 x 240 x 700 mm, wall 14 mm, diaphragm 8 mm at z = 450 mm, table side = +y (posterior)."""
    n = (np.array([300, 240, 700]) / voxel_mm).astype(int) + 4
    g = (np.indices(n).astype(float) - 2) * voxel_mm
    x, y, z = g[0] - 150, g[1] - 120, g[2]
    body = (x / 150) ** 2 + (y / 120) ** 2 <= 1.0
    body &= (z >= 0) & (z <= 700)
    inner = (x / 136) ** 2 + (y / 106) ** 2 <= 1.0
    inner &= (z >= 40) & (z <= 660)
    vol = np.zeros(n, np.uint8)
    vol[body] = WALL
    vol[inner & (z < 446)] = ABDO
    vol[inner & (z >= 446) & (z < 454)] = DIAPHRAGM
    vol[inner & (z >= 454)] = THORAX
    return vol, np.zeros(3)
