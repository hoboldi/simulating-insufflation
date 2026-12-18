"""Fuse the points of many frames into one sparse voxel grid in the CT.

A whole case is ~186k frames with a few thousand points each: about a billion points, too many to
keep. Each point instead adds to the voxel (a cube of ``voxel_mm``) it falls in. Per voxel we keep:

    point_sum, colour_sum, weight   -> mean position and mean colour (weighted)
    frames                          -> in how many frames the voxel was seen
    first_s, last_s                 -> when it was first and last seen (case time, s)

Adding is cheap: each frame is reduced to its own voxels and queued; the queue is folded into the
grid now and then. Grids of different jobs merge the same way (``merge``), so a case can be split
over a Slurm array and put together at the end.
"""
from pathlib import Path

import numpy as np

_BITS = 21                    # bits per axis in the packed voxel key
_OFFSET = 1 << (_BITS - 1)    # voxel indices from -2^20 to 2^20 - 1 (about +-1 km at 1 mm)
_MASK = (1 << _BITS) - 1
_FIELDS = ("keys", "point_sum", "colour_sum", "weight", "frames", "first_s", "last_s")


class VoxelGrid:
    def __init__(self, voxel_mm=1.0):
        self.voxel_mm = float(voxel_mm)
        self.keys = np.zeros(0, np.int64)
        self.point_sum = np.zeros((0, 3))
        self.colour_sum = np.zeros((0, 3))
        self.weight = np.zeros(0)
        self.frames = np.zeros(0, np.int32)
        self.first_s = np.zeros(0)
        self.last_s = np.zeros(0)
        self._queue, self._queued = [], 0

    # --- adding -----------------------------------------------------------------------------
    def add(self, points, colours, time_s, weights=None):
        """The points (N, 3, mm) one frame saw, with their colours (N, 3, 0-255), at case time time_s."""
        points = np.asarray(points, float).reshape(-1, 3)
        colours = np.asarray(colours, float).reshape(-1, 3)
        weights = np.ones(len(points)) if weights is None else np.asarray(weights, float).ravel()
        good = np.isfinite(points).all(axis=1) & np.isfinite(weights) & (weights > 0)
        if not good.any():
            return
        points, colours, weights = points[good], colours[good], weights[good]
        keys = self.keys_of(points)
        # one entry per voxel of this frame, so "frames" counts each frame once
        keys, inverse = np.unique(keys, return_inverse=True)
        n = len(keys)
        self._queue.append({
            "keys": keys,
            "point_sum": _sum_rows(inverse, points * weights[:, None], n),
            "colour_sum": _sum_rows(inverse, colours * weights[:, None], n),
            "weight": np.bincount(inverse, weights, n),
            "frames": np.ones(n, np.int32),
            "first_s": np.full(n, float(time_s)),
            "last_s": np.full(n, float(time_s)),
        })
        self._queued += n
        if self._queued > 5_000_000:
            self._fold()

    def merge(self, other):
        """Add another grid (same voxel size) into this one."""
        if not np.isclose(other.voxel_mm, self.voxel_mm):
            raise ValueError(f"voxel sizes differ: {self.voxel_mm} vs {other.voxel_mm} mm")
        other._fold()
        self._queue.append({f: getattr(other, f) for f in _FIELDS})
        self._queued += len(other.keys)
        self._fold()

    def _fold(self):
        """Fold the queue into the grid: entries with the same key are combined."""
        if not self._queue:
            return
        parts = [{f: getattr(self, f) for f in _FIELDS}] + self._queue
        joined = {f: np.concatenate([p[f] for p in parts]) for f in _FIELDS}
        order = np.argsort(joined["keys"], kind="stable")
        keys = joined["keys"][order]
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        self.keys = keys[starts]
        for f, reduce in (("point_sum", np.add), ("colour_sum", np.add), ("weight", np.add),
                          ("frames", np.add), ("first_s", np.minimum), ("last_s", np.maximum)):
            setattr(self, f, reduce.reduceat(joined[f][order], starts, axis=0))
        self._queue, self._queued = [], 0

    # --- reading ----------------------------------------------------------------------------
    def __len__(self):
        self._fold()
        return len(self.keys)

    def keys_of(self, points):
        index = np.floor(np.asarray(points, float) / self.voxel_mm).astype(np.int64) + _OFFSET
        if (index < 0).any() or (index > _MASK).any():
            raise ValueError("points outside the range a voxel key can hold")
        return (index[:, 0] << (2 * _BITS)) | (index[:, 1] << _BITS) | index[:, 2]

    def voxel_index(self):
        """(N, 3) integer voxel indices (i, j, k) of the occupied voxels."""
        self._fold()
        k = self.keys
        return np.column_stack([(k >> (2 * _BITS)) & _MASK, (k >> _BITS) & _MASK, k & _MASK]) - _OFFSET

    def points(self):
        """(N, 3) mean position (mm) of the points in each voxel."""
        self._fold()
        return self.point_sum / self.weight[:, None]

    def colours(self):
        """(N, 3) mean colour (uint8) of each voxel."""
        self._fold()
        return np.clip(np.round(self.colour_sum / self.weight[:, None]), 0, 255).astype(np.uint8)

    # --- files ------------------------------------------------------------------------------
    def save(self, path):
        self._fold()
        np.savez_compressed(path, voxel_mm=self.voxel_mm, keys=self.keys,
                            point_sum=self.point_sum.astype(np.float64),
                            colour_sum=self.colour_sum.astype(np.float64), weight=self.weight,
                            frames=self.frames, first_s=self.first_s.astype(np.float32),
                            last_s=self.last_s.astype(np.float32))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            grid = cls(float(f["voxel_mm"]))
            for name in _FIELDS:
                setattr(grid, name, f[name].astype(getattr(grid, name).dtype))
        return grid

    def to_ply(self, path, min_frames=1):
        """Voxels seen in at least min_frames frames as a coloured point cloud (binary PLY), with the
        frame count as a scalar ("frames"): opens in CloudCompare and MeshLab."""
        keep = self.frames >= min_frames if len(self) else np.zeros(0, bool)
        xyz = self.points()[keep].astype(np.float32)
        rgb = self.colours()[keep]
        frames = self.frames[keep].astype(np.int32)
        vertex = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"),
                                           ("green", "u1"), ("blue", "u1"), ("frames", "<i4")])
        vertex["x"], vertex["y"], vertex["z"] = xyz.T
        vertex["red"], vertex["green"], vertex["blue"] = rgb.T
        vertex["frames"] = frames
        header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertex)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  "property int frames\nend_header\n")
        with open(Path(path), "wb") as f:
            f.write(header.encode("ascii"))
            f.write(vertex.tobytes())


def _sum_rows(inverse, values, n):
    """Sum of the rows of values (N, 3) that share an index in inverse: (n, 3)."""
    return np.column_stack([np.bincount(inverse, values[:, c], n) for c in range(values.shape[1])])
