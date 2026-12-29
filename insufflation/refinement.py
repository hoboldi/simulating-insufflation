"""Conservative post CT refinement. No reference or simulation geometry is read."""
import numpy as np
from scipy import ndimage as ndi

from .compartment import largest


def distance(mask, sp):
    return ndi.distance_transform_edt(mask, sampling=sp)


def locate(mask, stride, sp):
    counts = mask.sum(axis=(0, 1))
    hits = np.flatnonzero(counts)
    if not hits.size:
        return dict(ml=0., peak=None, native_k_range=None, slice_ml=0.)
    k = int(counts.argmax())
    ij = np.argwhere(mask[:, :, k])
    centre = ij[np.argmin(np.linalg.norm(ij - np.median(ij, axis=0), axis=1))]
    return dict(ml=float(counts.sum()*sp.prod()/1000), peak=(np.r_[centre, k]*stride).tolist(),
                native_k_range=(hits[[0, -1]]*stride[2]).tolist())


def anatomy(labels, hu, sp):
    protect = distance(~labels["protect"], sp) <= 5
    bone = (hu >= 300) & (hu < 1800) & (distance(~labels["spine"], sp) <= 4)
    near = distance(~bone, sp) <= 40 if bone.any() else np.zeros_like(bone)
    return protect, bone, near


def prompts(visc, labels, hu, sp, stride, focus):
    protected, bone, near = anatomy(labels, hu, sp)
    tissue = (hu > -120) & (hu < 200)
    wall = labels["24"] & tissue
    dia = labels["23"] & tissue
    valid = visc & ~protected
    chosen = []
    peak = np.arange(hu.shape[2]) * stride[2]
    band = np.abs(peak - focus) * sp[2] / stride[2] <= 20
    # Spatially distinct points inside the CT/label conflicts. No negative
    # inferred from posterior position or muscle-like attenuation alone.
    for name, mask, n, depth in (
        ("focal paraspinal wall", wall & near & band, 2, 3),
        ("posterior skeletal", bone, 1, 2),
        ("paraspinal wall", wall & near, 2, 3),
        ("wall", wall, 2, 4),
        ("diaphragm", dia, 1, 2.5)):
        conflict = mask & valid
        if not conflict.any():
            continue
        d = distance(conflict, sp)
        for _ in range(n):
            idx = np.array(np.unravel_index(d.argmax(), d.shape))
            if d[tuple(idx)] < depth:
                break
            chosen.append(dict(ijk=(idx*stride).tolist(), positive=False, type="point", source=name))
            radius = np.ceil(35/sp).astype(int)
            box = tuple(slice(max(0, i-r), i+r+1) for i,r in zip(idx,radius))
            valid[box] = False
            d[box] = 0
    return chosen


def skin_cleanup(body, protect, sp):
    """Prune long thin protrusions only. Preserve the trunk surface exactly."""
    core = largest(distance(body, sp) > 5)
    dist = distance(~core, sp)
    branches = body & (dist > 7)
    lab, _ = ndi.label(branches, np.ones((3, 3, 3)))
    remove = np.zeros_like(body)
    for i, box in enumerate(ndi.find_objects(lab), 1):
        if box is None or max((s.stop-s.start)*mm for s,mm in zip(box,sp)) < 22:
            continue
        part = lab[box] == i
        if (part & protect[box]).any() or dist[box][part].max() < 15:
            continue
        p = np.argwhere(part) * sp
        eig = np.linalg.eigvalsh(np.cov(p.T))
        if eig[2] >= 9 * eig[1] and eig[1] < 16:
            remove[box] |= part
    return body & ~remove


def constrain(original, prediction, labels, protected, bone, near, hu, sp):
    """Allow local retractions only. Protect all previously included labelled organs."""
    def around(mask, radius):
        return distance(~mask, sp) <= radius if mask.any() else mask
    wall = labels["24"] & (hu > -120) & (hu < 200)
    diaphragm = labels["23"] & (hu > -120) & (hu < 200)
    region = around(wall, 6) | around(diaphragm, 3) | around(bone, 10)
    agreed = ~prediction & region
    # Deep wall within the skeletal neighbourhood and dense skeletal voxels
    # provide separate CT evidence. Do not hard-exclude the thin diaphragm.
    strong = bone | ((distance(wall, sp) > 4) & near)
    possible = (agreed | strong) & ~protected & original
    # Only retract from an existing boundary, never carve out an isolated hole.
    external = ndi.binary_propagation(~original, mask=~original | possible)
    refined = original & ~external
    return reconnect(original, refined, protected | ~region)


def reconnect(original, refined, required):
    """Grow detached required regions back through original voxels until connected."""
    main = largest(refined)
    detached = ndi.binary_propagation(refined & required & ~main, mask=refined)
    while detached.any():
        growth = ndi.binary_dilation(detached, mask=original) | detached
        connected = ndi.binary_propagation(main, mask=main | growth)
        if np.array_equal(growth, detached):
            raise ValueError("Disconnected source mask")
        main = connected
        detached = growth & ~main
    if np.any((original & required) & ~main):
        raise ValueError("Would lose required anatomy")
    return main
