"""Stage 1 of the Bano chain: build the four regions (wall, diaphragm, abdominal viscera, thoracic viscera).

Inputs (all on the work grid, see scripts/bano_prepare.py): CT, body mask, BM labels, nnInteractive masks
(scripts/bano_nnint.py). Output: one label volume where every body voxel has exactly one region.

Method (own design, Bano 2012 does not describe its semi-manual segmentation):
  abdominal block = nnInteractive (liver, stomach, bowel, spleen, kidneys, bladder ...) + adjacent bowel gas,
                    holes filled, largest component, kept >= min_wall_mm away from the skin
  thoracic block  = nnInteractive (lungs + heart), closed and holes filled, largest component
  diaphragm       = voxels between the two blocks (sum of distances to both <= gap + thickness), plus BM label 23
                    near the gap, then closed until it separates the blocks
  wall            = body minus the rest (skin, muscle, ribs, spine ...)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .bano import ABDO, BACKGROUND, DIAPHRAGM, REGION_COLORS, REGION_NAMES, THORAX, WALL

BALL = ndimage.generate_binary_structure(3, 1)


def ball(r_vox: np.ndarray) -> np.ndarray:
    """Ellipsoidal structuring element with radii r_vox (voxels per axis)."""
    r = np.maximum(np.asarray(r_vox, float), 0.5)
    n = np.ceil(r).astype(int)
    g = np.mgrid[-n[0]:n[0] + 1, -n[1]:n[1] + 1, -n[2]:n[2] + 1].astype(float)
    return ((g[0] / r[0]) ** 2 + (g[1] / r[1]) ** 2 + (g[2] / r[2]) ** 2) <= 1.0


def largest_component(m: np.ndarray, structure=None) -> np.ndarray:
    lab, n = ndimage.label(m, structure=structure)
    if n <= 1:
        return m.copy()
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(np.argmax(sizes)))


def fill_holes_3d_and_slices(m: np.ndarray) -> np.ndarray:
    out = ndimage.binary_fill_holes(m)
    for axis in range(3):
        mv = np.moveaxis(m, axis, 0)
        ov = np.moveaxis(out, axis, 0)
        for i in range(mv.shape[0]):
            if mv[i].any():
                ov[i] |= ndimage.binary_fill_holes(mv[i])
    return out


def edt_mm(mask: np.ndarray, spacing) -> np.ndarray:
    """Distance (mm) of every voxel to the nearest voxel of `mask`."""
    return ndimage.distance_transform_edt(~mask, sampling=spacing)


def build_regions(work: dict, abdo_raw: np.ndarray, thor_raw: np.ndarray, rc: dict) -> tuple[np.ndarray, dict]:
    """Combine raw masks into the partition. Returns (labels uint8, log dict)."""
    g = work["grid"]
    sp = g.spacing
    body = work["body"]
    ct = work["ct"]
    log = {}
    dist_skin = ndimage.distance_transform_edt(body, sampling=sp)  # inside the body: distance to the outside

    # ---- abdominal block: nnInteractive + adjacent gas, inside the body, away from the skin
    abdo = abdo_raw & body
    gas = (ct < rc["gas_hu"]) & body & (dist_skin > rc["min_wall_mm"])
    gas_lab, _ = ndimage.label(gas)
    touching = np.unique(gas_lab[ndimage.binary_dilation(abdo, BALL, iterations=2) & gas])
    touching = touching[touching > 0]
    added = np.isin(gas_lab, touching) & ~thor_raw
    log["abdo_gas_added_ml"] = float(added.sum() * np.prod(sp) / 1000)
    abdo |= added
    abdo = ndimage.binary_closing(abdo, ball(3.0 / sp), iterations=1)
    abdo = fill_holes_3d_and_slices(abdo)
    abdo &= body & (dist_skin > rc["min_wall_mm"])

    # ---- thoracic block: lungs + heart, closed (mediastinum between them), holes filled
    thor = thor_raw & body & ~abdo
    thor = ndimage.binary_closing(thor, ball(6.0 / sp), iterations=1)
    thor = fill_holes_3d_and_slices(thor)
    thor &= body & (dist_skin > rc["min_wall_mm"]) & ~abdo

    # ---- diaphragm: a sheet of ~t mm in the middle of the gap between the blocks. Gap voxels on either side of
    # the sheet go to the nearer block, so the blocks meet the sheet (own design, assumption).
    t = rc["diaphragm_mm"]
    dmax = rc.get("diaphragm_gap_max_mm", 12.0)
    vox = float(sp.max())
    d_a = edt_mm(abdo, sp)
    d_t = edt_mm(thor, sp)
    between = ~abdo & ~thor & body & (d_a <= dmax) & (d_t <= dmax) & (dist_skin > rc["min_wall_mm"])
    sheet = between & (np.abs(d_a - d_t) <= t / 2 + 0.5 * vox)
    abdo |= between & ~sheet & (d_a < d_t)
    thor |= between & ~sheet & (d_t < d_a)
    # where the blocks touch, carve the sheet out of the thoracic side
    touch_zone = thor & (d_a <= t)
    log["touch_zone_ml"] = float(touch_zone.sum() * np.prod(sp) / 1000)
    diaph = sheet | touch_zone
    thor &= ~diaph
    log["gap_filled_ml"] = float((between & ~sheet).sum() * np.prod(sp) / 1000)

    # ---- clean-up: each block one component
    abdo = largest_component(abdo)
    thor = largest_component(thor) & ~abdo
    diaph &= ~abdo & ~thor
    contact = abdo & ndimage.binary_dilation(thor, BALL)
    log["abdo_thor_contact_voxels_before"] = int(contact.sum())
    thor &= ~ndimage.binary_dilation(abdo, BALL, iterations=1)
    diaph |= body & ~abdo & ~thor & ndimage.binary_dilation(abdo, BALL) & ndimage.binary_dilation(thor, BALL, iterations=2)

    labels = np.zeros(body.shape, np.uint8)
    labels[body] = WALL
    labels[diaph & body] = DIAPHRAGM
    labels[thor] = THORAX
    labels[abdo] = ABDO
    # diaphragm: keep pieces that touch both blocks; the rest becomes wall
    d = labels == DIAPHRAGM
    lab, n = ndimage.label(d, structure=np.ones((3, 3, 3)))
    near_a = ndimage.binary_dilation(labels == ABDO, BALL, iterations=2)
    near_t = ndimage.binary_dilation(labels == THORAX, BALL, iterations=2)
    keep = np.unique(lab[d & near_a & near_t])
    labels[d & ~np.isin(lab, keep[keep > 0])] = WALL
    # wall islands (not connected to the main wall): give them to the most common neighbouring region
    w = labels == WALL
    lab, n = ndimage.label(w)
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        main = 1 + int(np.argmax(sizes))
        objs = ndimage.find_objects(lab)
        moved = 0
        for i, sl in enumerate(objs, start=1):
            if i == main or sl is None:
                continue
            sl2 = tuple(slice(max(x.start - 1, 0), x.stop + 1) for x in sl)
            isl = lab[sl2] == i
            ring = ndimage.binary_dilation(isl, BALL) & ~isl
            neigh = labels[sl2][ring]
            neigh = neigh[(neigh != WALL) & (neigh != BACKGROUND)]
            if neigh.size:
                labels[sl2][isl] = np.bincount(neigh).argmax()
                moved += int(isl.sum())
        log["wall_islands_moved"] = {"n": int(n - 1), "voxels": moved}
    return labels, log


def check_regions(labels: np.ndarray, work: dict) -> dict:
    """Automatic checks of stage 1 (see task: done criteria)."""
    g = work["grid"]
    vox_ml = float(np.prod(g.spacing)) / 1000
    body = work["body"]
    out = {"volumes_ml": {}, "components": {}, "flags": []}
    for lab, nm in REGION_NAMES.items():
        m = labels == lab
        out["volumes_ml"][nm] = round(float(m.sum()) * vox_ml, 1)
        _, n = ndimage.label(m, structure=np.ones((3, 3, 3)))
        out["components"][nm] = int(n)
        if lab in (ABDO, THORAX) and n != 1:
            out["flags"].append(f"{nm}: {n} components")
    out["body_ml"] = round(float(body.sum()) * vox_ml, 1)
    out["unassigned_body_voxels"] = int((body & (labels == BACKGROUND)).sum())
    out["labels_outside_body"] = int((~body & (labels > 0)).sum())
    a, t = labels == ABDO, labels == THORAX
    out["abdo_thor_6contact"] = int((a & ndimage.binary_dilation(t, BALL)).sum())
    if out["abdo_thor_6contact"]:
        out["flags"].append("diaphragm does not separate the blocks")
    cav = a | t | (labels == DIAPHRAGM)
    out["cavity_touches_outside"] = int((cav & ndimage.binary_dilation(~body, BALL)).sum())
    if out["cavity_touches_outside"]:
        out["flags"].append("wall not closed: cavity touches the outside")
    # wall closed around the cavity, except at the scan ends: cavity voxels in the first/last slice
    out["cavity_in_end_slices"] = int(cav[:, :, 0].sum() + cav[:, :, -1].sum())
    # overlap with BM labels 23, 24, 25
    for L, region in ((23, DIAPHRAGM), (24, WALL), (25, ABDO)):
        key = f"label{L}"
        if key in work:
            bm = work[key]
            n = int(bm.sum())
            inside = {REGION_NAMES[r]: round(float((bm & (labels == r)).sum()) / max(n, 1), 3) for r in REGION_NAMES}
            out[f"bm{L}_share_in_region"] = inside
    if "label24" in work:  # inner surface of BM wall vs our cavity: distance of BM-24 voxels into our cavity
        d_in = ndimage.distance_transform_edt(cav, sampling=g.spacing)
        v = d_in[work["label24"] & cav]
        out["bm24_depth_into_cavity_mm"] = {"n": int(v.size), "median": float(np.median(v)) if v.size else 0.0,
                                            "p90": float(np.percentile(v, 90)) if v.size else 0.0}
    return out


# ---------------------------------------------------------------- rendering (matplotlib, PNG into outputs/)


def render_overlays(ct: np.ndarray, grid, masks: dict, path, title: str = "", n_slices: int = 5,
                    outlines: dict | None = None, center=None, extent=None) -> None:
    """3 rows (axial, coronal, sagittal) x n_slices. masks: name -> (bool volume, RGB). outlines: name -> (bool, RGB)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sp = grid.spacing
    if extent is None:
        nz = np.argwhere(np.any([m for m, _ in masks.values()], axis=0)) if masks else np.argwhere(ct > -500)
        lo, hi = nz.min(0), nz.max(0)
    else:
        lo, hi = np.asarray(extent[0]), np.asarray(extent[1])
    fig, axes = plt.subplots(3, n_slices, figsize=(4 * n_slices, 12))
    for row, axis in enumerate((2, 1, 0)):  # axial (k), coronal (j), sagittal (i)
        pos = np.linspace(lo[axis], hi[axis], n_slices + 2)[1:-1].astype(int)
        for c, s in enumerate(pos):
            sl = [slice(None)] * 3
            sl[axis] = s
            img = np.clip(ct[tuple(sl)].astype(float), -400, 400)
            rgb = np.repeat(((img + 400) / 800)[..., None], 3, -1)
            for m, col in masks.values():
                mm = m[tuple(sl)]
                rgb[mm] = 0.55 * rgb[mm] + 0.45 * np.asarray(col) / 255
            if outlines:
                for m, col in outlines.values():
                    mm = m[tuple(sl)]
                    edge = mm & ~ndimage.binary_erosion(mm)
                    rgb[edge] = np.asarray(col) / 255
            # display: rows = second remaining axis reversed so S / A is up
            other = [a for a in range(3) if a != axis]
            asp = sp[other[1]] / sp[other[0]]
            im = np.transpose(rgb, (1, 0, 2))  # rows = other[1], cols = other[0]
            if axis != 2:  # coronal/sagittal: S up
                im = im[::-1]
                asp = sp[2] / sp[other[0]]
            ax = axes[row, c]
            ax.imshow(im, aspect=asp, interpolation="nearest")
            ax.set_title(f"{'ijk'[axis]}={s}", fontsize=9)
            ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.asarray(c) / 255) for _, c in masks.values()]
    if outlines:
        handles += [plt.Line2D([0], [0], color=np.asarray(c) / 255) for _, c in outlines.values()]
    fig.legend(handles, list(masks) + list(outlines or {}), loc="upper right")
    fig.suptitle(title + "  (rows: axial / coronal / sagittal; axial: anterior up, patient right on the left)")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def region_masks_for_render(labels: np.ndarray) -> dict:
    return {REGION_NAMES[r]: (labels == r, REGION_COLORS[r]) for r in (WALL, DIAPHRAGM, ABDO, THORAX)}
