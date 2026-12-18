"""DA3 wrapper checks that need DA3 installed (uv sync --group vision) but no weights, GPU or data."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("depth_anything_3")
from insufflation.vision.depth.mono import compare_paths  # noqa: E402


def test_compare_paths_recovers_scale_and_puts_da3_cameras_in_the_ct():
    """Tracked cameras in mm; DA3's are the same cameras in another frame and unit. compare_paths
    should give back the unit (scale), zero path error, and DA3's cameras at the tracked ones."""
    rng = np.random.default_rng(0)
    cam_to_ct = np.repeat(np.eye(4)[None], 12, axis=0)
    cam_to_ct[:, :3, :3] = Rotation.from_rotvec(rng.normal(scale=0.2, size=(12, 3))).as_matrix()
    cam_to_ct[:, :3, 3] = [100, -50, 300] + rng.normal(scale=15, size=(12, 3))

    scale, R, t = 0.02, Rotation.from_rotvec([0.3, -0.5, 1.0]).as_matrix(), np.array([1.0, 2.0, -3.0])
    ct_to_da3 = np.eye(4)
    ct_to_da3[:3, :3], ct_to_da3[:3, 3] = scale * R, t
    da3_cam_to_world = ct_to_da3 @ cam_to_ct
    da3_cam_to_world[:, :3, :3] /= scale  # rotations stay rotations; only positions scale

    found_scale, error, da3_in_ct = compare_paths(np.linalg.inv(da3_cam_to_world), np.linalg.inv(cam_to_ct))
    assert np.isclose(found_scale, scale, rtol=1e-6)
    assert error.max() < 1e-6
    assert np.allclose(da3_in_ct, cam_to_ct, atol=1e-6)
