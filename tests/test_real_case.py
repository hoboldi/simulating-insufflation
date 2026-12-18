"""Checks on a real ATLAS case. Skipped unless INSUFFLATION_CASE_DIR points at a <case>_training folder.

    INSUFFLATION_CASE_DIR=/path/to/<case>_training uv run --no-sync python -m pytest tests/test_real_case.py -v

Reads only the .h5 (no CT, no video), so it is light enough for the login node.
The data stays on the cluster; nothing here prints or saves patient data.
"""
import os

import numpy as np
import pytest

from insufflation.data.cases import AtlasCase

CASE_DIR = os.environ.get("INSUFFLATION_CASE_DIR")
pytestmark = pytest.mark.skipif(not CASE_DIR, reason="set INSUFFLATION_CASE_DIR to run on real data")


@pytest.fixture(scope="module")
def case():
    return AtlasCase(CASE_DIR)


@pytest.fixture(scope="module")
def tracked_rows(case):
    rows = np.flatnonzero(case.tracked)
    assert len(rows) > 0, "no tracked frames in this case"
    return rows[:: max(1, len(rows) // 50)]


def test_chain_round_trip(case, tracked_rows):
    """camera -> CT -> camera gives the points back (the four moves are exactly reversible)."""
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 50.0], [10.0, -20.0, 80.0]])
    for row in tracked_rows:
        poses = case.poses_at_row(row)
        assert np.allclose(poses.ct_to_camera(poses.camera_to_ct(points)), points, atol=1e-6)


def test_camera_positions_are_finite_and_in_plausible_range(case, tracked_rows):
    """Camera positions in the CT are real numbers and within about a metre of each other (mm units)."""
    positions = np.array([case.poses_at_row(row).camera_position_in_ct() for row in tracked_rows])
    assert np.all(np.isfinite(positions))
    assert np.ptp(positions, axis=0).max() < 1000


def test_pixel_ray_goes_forward_in_the_camera(case):
    """The middle pixel's ray points along +z of the camera (OpenCV: z forward)."""
    ray = case.camera.pixel_to_ray([[case.camera.K[0, 2], case.camera.K[1, 2]]])[0]
    assert ray[2] > 0.99


def test_vectorised_chain_matches_frame_poses(case, tracked_rows):
    """AtlasCase.camera_to_ct_matrices (all rows at once) == FramePoses.camera_to_ct_pose (one row)."""
    matrices = case.camera_to_ct_matrices(tracked_rows)
    for row, matrix in zip(tracked_rows, matrices):
        assert np.allclose(case.poses_at_row(row).camera_to_ct_pose().as_matrix(), matrix, atol=1e-4)  # mm


def test_find_windows_respects_the_baseline_range(case):
    from insufflation.vision.depth.windows import find_windows
    windows = find_windows(case, views=8, step=15, count=3, min_baseline_mm=10, max_baseline_mm=80)
    for window in windows:
        assert 10 <= window.baseline_mm <= 80
        assert case.tracked[window.rows].all()
