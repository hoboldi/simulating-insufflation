"""Signed distance to the cavity wall, on a synthetic CT (no data needed)."""
import numpy as np

from insufflation.data.ct import CTVolume
from insufflation.evaluation.metrics import CavitySurface, surface_distance_stats

SPACING = np.array([0.8, 0.8, 1.25])  # anisotropic, like the real CTs
ORIGIN = np.array([-100.0, -80.0, -60.0])
CENTRE = np.array([0.0, 0.0, 0.0])
RADIUS = 40.0
BLOB = np.array([0.0, 60.0, 0.0])  # a separate gas pocket (bowel), 60 mm from the centre


def synthetic_ct():
    """Tissue (40 HU) with a gas sphere (the cavity) and a small gas blob not connected to it."""
    shape = (250, 200, 100)
    ct = CTVolume.from_array(np.full(shape, 40), SPACING, ORIGIN)
    points = ct.to_ct(np.indices(shape).reshape(3, -1).T)
    gas = (np.linalg.norm(points - CENTRE, axis=1) < RADIUS) | (np.linalg.norm(points - BLOB, axis=1) < 8)
    ct.hu.reshape(-1)[gas] = -1000
    return ct


def on_sphere(radius, n=300, seed=0):
    directions = np.random.default_rng(seed).normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return CENTRE + radius * directions


def test_signed_distance_to_the_cavity_wall():
    ct = synthetic_ct()
    for offset in (-6.0, -2.0, 0.0, 3.0, 8.0):
        points = on_sphere(RADIUS + offset)
        surface = CavitySurface(ct, points, cameras=[CENTRE])
        found = surface.signed_distance(points)
        assert np.all(np.abs(found - offset) < SPACING.max() / 2 + 0.1), (offset, np.abs(found - offset).max())
    assert surface.share_of_cameras_in_cavity == 1.0


def test_other_gas_is_not_the_cavity_wall():
    """A point in the bowel-gas blob is beyond the cavity wall (tissue side), ~12 mm from it."""
    ct = synthetic_ct()
    point = BLOB - [0, 8, 0]  # the blob's edge nearest the cavity: 52 mm from the centre
    surface = CavitySurface(ct, [point], cameras=[CENTRE])
    assert abs(surface.signed_distance([point])[0] - 12.0) < 1.0


def test_stats_and_nan_outside_the_box():
    ct = synthetic_ct()
    points = np.vstack([on_sphere(RADIUS - 5, 100), on_sphere(RADIUS + 5, 100), [[np.nan] * 3]])
    surface = CavitySurface(ct, points[:-1], cameras=[CENTRE], margin_mm=5)
    signed = surface.signed_distance(np.vstack([points, [[500.0, 0, 0]]]))
    assert np.isnan(signed[-2:]).all()
    stats = surface_distance_stats(signed)
    assert stats["points"] == 200
    assert stats["share_in_gas_beyond_2mm"] == 0.5 and stats["share_in_tissue_beyond_2mm"] == 0.5
    assert abs(stats["median_abs_mm"] - 5) < 0.8
