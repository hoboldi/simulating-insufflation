"""The CT: Hounsfield units (HU) on a voxel grid, placed in patient space.

Patient space ("LPS"), mm: +x to the patient's Left, +y Posterior (back), +z Superior (head).
Voxel (i, j, k) sits at   origin + (i, j, k) * spacing   (this CT's grid is aligned with LPS).

HU: gas about -1000, fat about -100, soft tissue +20..+60. The insufflated abdomen is filled with
gas, so walking along a viewing ray, the first tissue after the gas is the surface the pixel shows.
"""
import nrrd
import numpy as np
from scipy.ndimage import map_coordinates

GAS_HU = -500  # below this counts as gas: halfway between gas and fat


class CTVolume:
    def __init__(self, path):
        hu, header = nrrd.read(str(path))
        self.hu = hu.astype(np.int16)  # HU fit in int16: half the memory
        steps = np.array(header["space directions"])
        assert np.allclose(steps, np.diag(np.diag(steps))), "this code expects a CT grid aligned with LPS"
        self.spacing = np.diag(steps)                   # mm per voxel along i, j, k
        self.origin = np.array(header["space origin"])  # CT position of voxel (0, 0, 0)

    @classmethod
    def from_array(cls, hu, spacing, origin):
        """A CT from an HU array (i, j, k) with mm per voxel and the position of voxel (0, 0, 0)."""
        ct = cls.__new__(cls)
        ct.hu = np.asarray(hu, dtype=np.int16)
        ct.spacing = np.asarray(spacing, dtype=float)
        ct.origin = np.asarray(origin, dtype=float)
        return ct

    def first_surface_along_rays(self, start, directions, max_mm=250, step_mm=0.5):
        """Distance (mm) from start along each direction to the first tissue after gas; NaN if none.

        All rays walk forward together in small steps. A ray stops at its first non-gas sample after
        it has been in gas, so a start just inside tissue (trocar, small registration error) is fine.
        """
        distance = np.full(len(directions), np.nan)
        seen_gas = np.zeros(len(directions), dtype=bool)
        for step in np.arange(step_mm, max_mm, step_mm):
            walking = np.flatnonzero(np.isnan(distance))  # rays that have not stopped yet
            if len(walking) == 0:
                break
            hu = self.sample(start + step * directions[walking])
            seen_gas[walking] = seen_gas[walking] | (hu < GAS_HU)
            stopping = walking[seen_gas[walking] & (hu >= GAS_HU)]
            distance[stopping] = step
        return distance

    def surface_normals(self, points, h_mm=1.0):
        """Unit normals (N, 3) at surface points: the direction in which HU drops fastest (into the gas)."""
        normals = np.zeros((len(points), 3))
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = h_mm
            normals[:, axis] = self.sample(points - step) - self.sample(points + step)
        length = np.linalg.norm(normals, axis=1).reshape(-1, 1)
        return normals / (length + 1e-6)

    def sample(self, points):
        """HU at CT points (N, 3). Points fall between voxel centres, so map_coordinates blends the
        8 surrounding voxels (trilinear interpolation). Outside the scan counts as gas."""
        voxels = self.to_voxel(np.asarray(points, dtype=float))
        return map_coordinates(self.hu, voxels.T, order=1, cval=-1000.0, output=np.float32)

    def to_voxel(self, points):
        """CT position (mm) -> voxel index (i, j, k), as decimals."""
        return (points - self.origin) / self.spacing

    def to_ct(self, voxels):
        """Voxel index (i, j, k) -> CT position (mm)."""
        return self.origin + voxels * self.spacing


def load_body_surface(path, keep=20000):
    """Every n-th vertex (N, 3) of the body surface mesh (.obj, already in CT mm), for 3D plots."""
    with open(path) as f:
        vertices = [line.split()[1:4] for line in f if line.startswith("v ")]
    return np.array(vertices[:: max(1, len(vertices) // keep)], dtype=float)


def cast_rays(camera, ct, poses, pixels):
    """For each pixel (N, 2): the CT point it sees (N, 3), how far in front of the camera that is
    (N,), and how directly the surface faces the camera (N,). NaN where no tissue is hit."""
    rays_in_camera = camera.pixel_to_ray(pixels)  # unit directions in the camera frame
    start = poses.camera_position_in_ct()
    # A direction in the CT = where a point 1 mm along the ray lands, minus where the camera is.
    rays_in_ct = poses.camera_to_ct(rays_in_camera) - start

    distance = ct.first_surface_along_rays(start, rays_in_ct).reshape(-1, 1)
    hits = start + distance * rays_in_ct
    depth = distance[:, 0] * rays_in_camera[:, 2]  # how far in front of the camera (its z)

    facing = np.full(len(hits), np.nan)
    hit = ~np.isnan(depth)
    normals = ct.surface_normals(hits[hit])
    facing[hit] = np.clip(-np.sum(normals * rays_in_ct[hit], axis=1), 0, 1)  # cos(angle between them)
    return hits, depth, facing
