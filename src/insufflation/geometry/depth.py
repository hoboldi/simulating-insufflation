"""Depth maps <-> 3D, for a pinhole camera (an undistorted image, see Camera.pinhole).

A depth map holds, for each pixel, how far in front of the camera (along z) the surface is. With K,
pixel (u, v) at depth z is the camera-frame point

    X = (u - cx) / fx * z        Y = (v - cy) / fy * z        Z = z
"""
import numpy as np
from scipy.ndimage import map_coordinates


def unproject(depth, K, pixels):
    """Pixels (N, 2) of a pinhole image with depths (N,) -> camera-frame points (N, 3)."""
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    depth = np.asarray(depth, dtype=float).reshape(-1)
    x = (pixels[:, 0] - K[0, 2]) / K[0, 0]
    y = (pixels[:, 1] - K[1, 2]) / K[1, 1]
    return np.column_stack([x * depth, y * depth, depth])


def depth_map_to_points(depth_map, K, stride=1, keep=None):
    """Every stride-th pixel of a depth map (H, W) -> pixels (N, 2) and camera-frame points (N, 3).

    Pixels with NaN depth, depth <= 0, or keep == False (an (H, W) mask) are left out.
    """
    height, width = depth_map.shape
    v, u = np.mgrid[0:height:stride, 0:width:stride]
    z = depth_map[v, u]
    good = np.isfinite(z) & (z > 0)
    if keep is not None:
        good &= np.asarray(keep)[v, u].astype(bool)
    pixels = np.column_stack([u[good], v[good]]).astype(float)
    return pixels, unproject(z[good], K, pixels)


def depth_along_rays(depth_map, K, rays):
    """The depth (N,) a pinhole depth map gives along camera-frame rays (N, 3); NaN off the image.

    Use it to read a depth map made on the undistorted image at the pixels of the recorded one:
    rays = case.camera.pixel_to_ray(recorded_pixels).
    """
    rays = np.asarray(rays, dtype=float).reshape(-1, 3)
    u = K[0, 0] * rays[:, 0] / rays[:, 2] + K[0, 2]
    v = K[1, 1] * rays[:, 1] / rays[:, 2] + K[1, 2]
    height, width = depth_map.shape
    inside = (rays[:, 2] > 0) & (u > -0.5) & (u < width - 0.5) & (v > -0.5) & (v < height - 0.5)
    u, v = np.clip(u, 0, width - 1), np.clip(v, 0, height - 1)
    depth = np.full(len(rays), np.nan)
    # order=1: bilinear; a NaN neighbour makes the result NaN, which is what we want at the edge
    depth[inside] = map_coordinates(depth_map.astype(float), [v[inside], u[inside]], order=1)
    return depth
