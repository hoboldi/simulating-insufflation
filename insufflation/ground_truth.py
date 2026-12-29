"""Independent CT-derived candidates for review, never approved anatomy by default."""
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from . import rough_regions
from .registration import apply


def candidates(ct):
    if not np.all(np.isfinite(ct.spacing) & (ct.spacing > 0)):
        raise ValueError("Expected increasing LPS grid")
    stride = np.maximum(1, np.rint(1.5 / ct.spacing).astype(int))
    rr = rough_regions.compute(ct, tuple(int(x) for x in stride))
    masks = {"skin": rr.labels > 0}
    if (rr.labels == 4).any():
        masks["gas"] = rr.labels == 4
    return masks, stride, rr.stats


def extract(mask, spacing, origin, transform):
    """Return a pre-LPS mesh, artificial boundary flags and diagnostics."""
    spacing, origin, t = map(np.asarray, (spacing, origin, transform))
    if mask.ndim != 3 or mask.dtype != bool or not mask.any():
        raise ValueError("Expected nonempty 3D boolean mask")
    if (spacing.shape != (3,) or origin.shape != (3,) or not np.isfinite(origin).all()
            or not np.all(np.isfinite(spacing) & (spacing > 0))):
        raise ValueError("Invalid LPS grid")
    if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3))
            or not np.isclose(np.linalg.det(t[:3, :3]), 1)):
        raise ValueError("Expected proper post-to-pre rigid transform")
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), level=.5,
                                 gradient_direction="ascent", allow_degenerate=False)
    v = v.astype(float) - 1
    cut = ((v < 0) | (v > np.array(mask.shape) - 1)).any(axis=1)
    vertices = apply(t, origin + spacing * v)
    mesh = trimesh.Trimesh(vertices, f, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if not np.isfinite(vertices).all() or mesh.area_faces.min() <= 0:
        raise ValueError("Invalid surface")
    components, n = ndimage.label(mask)
    sizes = np.bincount(components.ravel())[1:]
    qc = dict(voxels=int(mask.sum()), voxel_ml=float(mask.sum() * spacing.prod() / 1000),
              components=int(n), largest_fraction=float(sizes.max() / sizes.sum()),
              border_voxels=[[int(np.take(mask, k, axis=i).sum()) for k in (0, -1)] for i in range(3)],
              cut_faces=int(cut[mesh.faces].any(axis=1).sum()), vertices=len(vertices),
              faces=len(f), area_mm2=float(mesh.area), min_area_mm2=float(mesh.area_faces.min()),
              bounds_pre_mm=mesh.bounds.tolist(), watertight=bool(mesh.is_watertight),
              winding_consistent=bool(mesh.is_winding_consistent), euler=int(mesh.euler_number),
              mesh_ml=float(mesh.volume / 1000) if mesh.is_volume else None)
    return vertices, np.asarray(mesh.faces).copy(), cut, qc
