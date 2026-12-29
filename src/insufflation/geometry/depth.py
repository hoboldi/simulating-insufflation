"""Depth maps <-> 3D: unproject a depth map to a point cloud in the camera frame.

Depth here is Z, the distance along the optical axis (not along the ray). For an undistorted pinhole camera
with intrinsics K, pixel (u, v) with depth Z is the camera-frame point

    X = (u - cx) * Z / fx        Y = (v - cy) * Z / fy        Z = Z

(OpenCV frame: x right, y down, z forward), the inverse of ``Camera.project`` in ``camera.py``. The units of
the points are the units of the depth map.
"""
import numpy as np


def unproject(depth, K):
    """Depth map (H, W) -> camera-frame points (H, W, 3); pixels without depth (nan, <= 0) stay nan."""
    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z = np.where(depth > 0, depth, np.nan)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=-1)


def write_ply(path, points, colors=None):
    """Points (N, 3) and optional uint8 RGB colours (N, 3) -> binary PLY, readable by MeshLab/CloudCompare/open3d."""
    points = np.asarray(points, dtype="<f4").reshape(-1, 3)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    rows = np.empty(len(points), dtype=fields)
    rows["x"], rows["y"], rows["z"] = points.T
    if colors is not None:
        colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        rows["red"], rows["green"], rows["blue"] = colors.T
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += [f"property {'float' if t == '<f4' else 'uchar'} {name}" for name, t in fields]
    header += ["end_header", ""]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(rows.tobytes())
