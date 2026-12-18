"""Surface distances: a reconstruction from the video vs the post-insufflation CT.

The reference surface is the wall of the insufflated cavity: the boundary of the gas the tracked
camera sits in. ``CavitySurface.signed_distance`` says, for each reconstructed point, how far it is
from that wall and on which side:

    < 0   in the gas, in front of the real surface: the reconstruction is too shallow there
    > 0   beyond the wall, in tissue: too deep
"""
import numpy as np
from scipy import ndimage
from scipy.ndimage import map_coordinates

from insufflation.data.ct import GAS_HU


class CavitySurface:
    """The wall of the insufflated cavity in the CT, as a signed distance field (mm).

    The cavity is the connected piece of gas (HU < GAS_HU) that holds the most tracked camera
    positions, so bowel gas, the lungs and the room air (where a camera outside the body would be)
    don't count as cavity. Only a box around the given points
    and cameras (plus margin_mm) is used, to save memory: ``signed_distance`` is NaN outside it.

    ct: CTVolume; points: (N, 3) CT points that will be measured (sets the box, NaN rows ignored);
    cameras: (M, 3) tracked camera positions in the CT.
    """

    def __init__(self, ct, points, cameras, margin_mm=20.0):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        cameras = np.asarray(cameras, dtype=float).reshape(-1, 3)
        everything = np.vstack([points[np.isfinite(points).all(axis=1)], cameras])
        corners = ct.to_voxel(np.array([everything.min(axis=0) - margin_mm, everything.max(axis=0) + margin_mm]))
        low = np.clip(np.floor(corners.min(axis=0)).astype(int), 0, ct.hu.shape)
        high = np.clip(np.ceil(corners.max(axis=0)).astype(int) + 1, 0, ct.hu.shape)
        gas = ct.hu[tuple(slice(a, b) for a, b in zip(low, high))] < GAS_HU

        labels, _ = ndimage.label(gas)
        at_camera = np.round(ct.to_voxel(cameras)).astype(int) - low
        in_box = np.all((at_camera >= 0) & (at_camera < gas.shape), axis=1)
        camera_labels = labels[tuple(at_camera[in_box].T)]
        counts = np.bincount(camera_labels, minlength=2)
        counts[0] = 0  # label 0 is tissue
        if counts.any():
            cavity = labels == counts.argmax()
            self.share_of_cameras_in_cavity = round(float(counts.max() / len(cameras)), 3)
        else:
            self.share_of_cameras_in_cavity = 0.0
            print("WARNING: no tracked camera is in the gas of the CT: all gas counts as cavity", flush=True)
            cavity = gas

        # Distance from each voxel centre to the nearest voxel centre on the other side of the wall.
        # The wall itself lies about half a voxel from both, so half a voxel comes off each side.
        half = float(np.mean(ct.spacing)) / 2
        inside = ndimage.distance_transform_edt(cavity, sampling=ct.spacing)
        outside = ndimage.distance_transform_edt(~cavity, sampling=ct.spacing)
        self.sdf = np.where(cavity, half - inside, outside - half).astype(np.float32)
        self.origin = ct.to_ct(low)  # CT position of the box's first voxel
        self.spacing = np.asarray(ct.spacing, dtype=float)

    def signed_distance(self, points):
        """Signed distance (N,) in mm from CT points (N, 3) to the cavity wall: < 0 in the gas,
        > 0 in tissue; NaN outside the box or for NaN points. Trilinear between voxel centres."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        voxels = (points - self.origin) / self.spacing
        out = np.full(len(points), np.nan)
        good = np.isfinite(voxels).all(axis=1)
        out[good] = map_coordinates(self.sdf, voxels[good].T, order=1, cval=np.nan)
        return out


def surface_distance_stats(signed_mm, near_mm=2.0):
    """Summary of signed distances to the CT surface (mm, NaN ignored)."""
    s = np.asarray(signed_mm, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if not len(s):
        return {"points": 0}
    return {"points": int(len(s)),
            "signed_mm": percentiles(s),
            "median_abs_mm": round(float(np.median(np.abs(s))), 2),
            "share_within_mm": {f"{t:g}": round(float((np.abs(s) < t).mean()), 3) for t in (2, 5, 10)},
            f"share_in_gas_beyond_{near_mm:g}mm": round(float((s <= -near_mm).mean()), 3),
            f"share_in_tissue_beyond_{near_mm:g}mm": round(float((s >= near_mm).mean()), 3)}


def percentiles(values):
    """min, p10, p25, median, p75, p90, max of the finite values (None skipped); None if there are none."""
    values = np.asarray([v for v in np.ravel(values) if v is not None], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    p = np.percentile(values, [0, 10, 25, 50, 75, 90, 100])
    return dict(zip(["min", "p10", "p25", "median", "p75", "p90", "max"], np.round(p, 3).tolist()))
