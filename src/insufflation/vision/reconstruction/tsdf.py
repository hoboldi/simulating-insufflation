"""Fuse posed depth maps into ONE surface: a truncated signed distance field (TSDF) on a voxel grid.

Every depth map says, for each voxel along its rays, how far in front of (+) or behind (-) the surface
the voxel lies, cut off at +-trunc_mm. The voxel keeps the weighted mean over all frames; the surface is
where that mean crosses zero. Walls less than about trunc_mm apart therefore average into one. A frame
that looks *through* a voxel votes "empty" (+1), which removes walls that other frames see past.

Unlike fusion.py (VoxelGrid: every 1 mm voxel that holds a point stays), a wall seen twice, a few mm
apart, does not stay two walls. Align the chunks first (align.py): this only averages what is left.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Surface:
    points: np.ndarray   # (N, 3) mm
    normals: np.ndarray  # (N, 3) towards the camera side
    colours: np.ndarray  # (N, 3) uint8
    frames: np.ndarray   # (N,) how many frames saw the surface here


def fuse(data, cam_to_ct, images=None, voxel_mm=2.0, trunc_mm=8.0, empty_weight=0.3, min_frames=3,
         max_depth_mm=200.0, max_voxels=60e6):
    """data: align.PosedDepth; cam_to_ct: (F, 4, 4); images: (F, H, W, 3) uint8 on the depth pixels."""
    device, K = data.depth.device, data.K.float()
    low, shape = bounds(data, cam_to_ct, voxel_mm, trunc_mm, max_depth_mm, max_voxels)
    axes = [torch.arange(n, device=device, dtype=torch.float32) * voxel_mm for n in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)  # relative to low
    total = torch.zeros(len(grid), device=device)
    weight, seen = torch.zeros_like(total), torch.zeros_like(total)
    colour, colour_weight = torch.zeros(len(grid), 3, device=device), torch.zeros_like(total)
    H, W = data.depth.shape[1:]
    for f in range(len(data.depth)):
        R, t = cam_to_ct[f, :3, :3].float(), (cam_to_ct[f, :3, 3] - low).float()
        p = (grid - t) @ R
        z = p[:, 2].clamp(min=1e-3)
        u, v = (K[0, 0] * p[:, 0] / z + K[0, 2]).round(), (K[1, 1] * p[:, 1] / z + K[1, 2]).round()
        at = torch.nonzero((p[:, 2] > 2) & (z < max_depth_mm) & (u >= 0) & (v >= 0) & (u < W) & (v < H)).ravel()
        ui, vi, z = u[at].long(), v[at].long(), z[at]
        d, n = data.depth[f, vi, ui], data.normals[f, vi, ui].float()
        # distance to the surface itself, not along the ray: times the cosine between ray and normal
        ray = p[at] / p[at].norm(dim=1, keepdim=True)
        cosine = -(n * ray).sum(1)
        distance = (d - z) * (n[:, 2].abs()).clamp(min=0.2)
        good = torch.isfinite(distance) & (cosine > 0.15) & (d < max_depth_mm) & (distance > -trunc_mm)
        at, distance, cosine, ui, vi = at[good], distance[good], cosine[good], ui[good], vi[good]
        near = distance < trunc_mm
        w = torch.where(near, cosine, empty_weight * cosine)
        total[at] += w * (distance / trunc_mm).clamp(max=1)
        weight[at] += w
        seen[at[near]] += 1
        if images is not None:
            close = distance.abs() < trunc_mm / 2
            rgb = torch.as_tensor(images[f], device=device).float()[vi[close], ui[close]]
            colour[at[close]] += rgb * cosine[close, None]
            colour_weight[at[close]] += cosine[close]
    tsdf = torch.where(weight > 0, total / weight.clamp(min=1e-6), torch.nan).view(shape)
    colour = (colour / colour_weight.clamp(min=1e-6)[:, None]).view(*shape, 3)
    return zero_crossings(tsdf, seen.view(shape), colour, low, voxel_mm, min_frames)


def bounds(data, cam_to_ct, voxel_mm, trunc_mm, max_depth_mm, max_voxels):
    """Corner and size of a box around (nearly) all surface points; stray points don't stretch it."""
    some = data.depth[:, ::8, ::8].double()
    H, W = some.shape[1:]
    v, u = torch.meshgrid(torch.arange(H, device=some.device) * 8, torch.arange(W, device=some.device) * 8, indexing="ij")
    ray = torch.stack([(u - data.K[0, 2]) / data.K[0, 0], (v - data.K[1, 2]) / data.K[1, 1], torch.ones_like(u)], -1)
    points = torch.einsum("fij,fhwj->fhwi", cam_to_ct[:, :3, :3], ray * some[..., None]) + cam_to_ct[:, None, None, :3, 3]
    points = points[torch.isfinite(some) & (some < max_depth_mm)].cpu().numpy()
    low, high = np.percentile(points, [0.2, 99.8], axis=0)
    low, high = low - trunc_mm - 2 * voxel_mm, high + trunc_mm + 2 * voxel_mm
    shape = tuple(int(n) for n in np.ceil((high - low) / voxel_mm))
    if np.prod(shape, dtype=float) > max_voxels:
        raise ValueError(f"grid of {shape} voxels is too large: use a larger voxel_mm or fewer clips")
    return torch.tensor(low, device=some.device), shape


def zero_crossings(tsdf, seen, colour, low, voxel_mm, min_frames):
    """Points where the TSDF changes sign between neighbouring voxels, placed by linear interpolation."""
    gradient = torch.stack(torch.gradient(tsdf), -1)
    found = {"points": [], "normals": [], "colours": [], "frames": []}
    for axis in range(3):
        n = tsdf.shape[axis]
        a, b = tsdf.narrow(axis, 0, n - 1), tsdf.narrow(axis, 1, n - 1)
        frames = torch.minimum(seen.narrow(axis, 0, n - 1), seen.narrow(axis, 1, n - 1))
        # a real crossing passes through small values; +1 next to -0.9 is the edge of what was seen
        index = torch.nonzero((a * b < 0) & ((a - b).abs() < 1) & (frames >= min_frames))
        i, j = index.clone(), index.clone()
        j[:, axis] += 1
        ta, tb = tsdf[tuple(i.T)], tsdf[tuple(j.T)]
        share = ta / (ta - tb)
        position = i.double()
        position[:, axis] += share
        normal = gradient[tuple(i.T)] * (1 - share[:, None]) + gradient[tuple(j.T)] * share[:, None]
        good = torch.isfinite(normal).all(1) & (normal.norm(dim=1) > 1e-6)
        found["points"].append((low + position * voxel_mm)[good])
        found["normals"].append(torch.nn.functional.normalize(normal[good], dim=1))
        nearest = torch.where(share[:, None] < 0.5, i, j)
        found["colours"].append(colour[tuple(nearest.T)][good])
        found["frames"].append(frames[tuple(i.T)][good])
    found = {k: torch.cat(v).cpu().numpy() for k, v in found.items()}
    return Surface(found["points"], found["normals"], np.clip(found["colours"], 0, 255).astype(np.uint8),
                   found["frames"].astype(np.int32))


def double_wall_share(points, normals, nearest_mm=4.0, farthest_mm=20.0, sample=20000, seed=0):
    """Share of the surface that has a second wall, facing the same way, 4-20 mm in front of or behind
    it. 0 = one wall everywhere. Real folds (bowel loops) count too, so compare with the CT surface's."""
    from scipy.spatial import cKDTree

    if len(points) < 10:
        return float("nan")
    pick = np.random.default_rng(seed).choice(len(points), min(sample, len(points)), replace=False)
    tree, double = cKDTree(points), np.zeros(len(pick), bool)
    for distance in np.arange(nearest_mm, farthest_mm + 1e-6, 2.0):
        for side in (-1, 1):
            gap, other = tree.query(points[pick] + side * distance * normals[pick], distance_upper_bound=1.5, workers=-1)
            hit = np.isfinite(gap)
            hit[hit] = (normals[other[hit]] * normals[pick][hit]).sum(1) > 0.7
            double |= hit
    return round(float(double.mean()), 3)


def to_ply(surface, path):
    """Coloured points with normals and the frame count (binary PLY: CloudCompare, MeshLab)."""
    names = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("frames", "<i4")]
    vertex = np.empty(len(surface.points), dtype=names)
    for k, name in enumerate("xyz"):
        vertex[name], vertex["n" + name] = surface.points[:, k], surface.normals[:, k]
    for k, name in enumerate(("red", "green", "blue")):
        vertex[name] = surface.colours[:, k]
    vertex["frames"] = surface.frames
    kinds = {"<f4": "float", "u1": "uchar", "<i4": "int"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertex)}",
              *(f"property {kinds[kind]} {name}" for name, kind in names), "end_header", ""]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii") + vertex.tobytes())
