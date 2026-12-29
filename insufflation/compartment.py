"""Track B adaptation of Track A's post-CT compartment assembly."""
import numpy as np
from scipy import ndimage as ndi

from .rough_regions import fill_body


def largest(mask):
    labels, count = ndi.label(mask)
    if not count:
        raise ValueError("No component")
    return labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))


def boxes(reference, stride, shape):
    """Three 2D boxes at the largest annotated sections. Full CT indices, end exclusive."""
    result = []
    for axis in range(3):
        k = int(reference.sum(axis=tuple(i for i in range(3) if i != axis)).argmax())
        plane = np.argwhere(np.take(reference, k, axis=axis))
        if not len(plane):
            raise ValueError("Missing annotated section")
        bounds = iter(zip(plane.min(0), plane.max(0)))
        box = []
        for j, (s, n) in enumerate(zip(stride, shape)):
            if axis == j:
                box.append([int(k*s), int(k*s+1)])
            else:
                lo, hi = next(bounds)
                box.append([int(lo*s), int(min(n, (hi+1)*s))])
        result.append(dict(type="bbox", box=box, positive=True, source="Track A abdo section"))
    return result


def assemble(hu, body, block, spacing, support):
    """Separate free gas, fill small gaps and derive the compartment boundary."""
    r = np.ceil(3 / spacing).astype(int)
    offsets = np.indices(2*r + 1).reshape(3, -1).T - r
    ball = (np.linalg.norm(offsets * spacing, axis=1) <= 3).reshape(2*r+1)
    distance = ndi.distance_transform_edt(body, sampling=spacing)
    gas = largest((hu < -900) & (distance > 2) & body & ~block & support)
    def clean(mask):
        closed = ndi.binary_closing(mask, ball)
        return fill_body(closed) & body & support
    viscera = largest(clean(block & body & support) & ~gas)
    cavity = largest(clean(viscera | gas) | viscera | gas)
    if np.any((gas | viscera) & ~cavity):
        raise ValueError("Disconnected compartment. Inspect gas and visceral seeds")
    border = cavity & ~ndi.binary_erosion(cavity)
    thickness = distance[border]
    return dict(skin=body, inner_wall=cavity, abdominal_viscera=viscera, gas=gas), dict(
        wall_distance_p05_mm=float(np.percentile(thickness, 5)),
        border_under_6mm_fraction=float((thickness < 6).mean()),
        unassigned_cavity_voxels=int((cavity & ~(viscera | gas)).sum()))
