"""Geometry checks on synthetic numbers only (no data needed)."""
import numpy as np

from insufflation.geometry.camera import Camera
from insufflation.geometry.transforms import Pose

ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 degrees about z


def test_pose_apply_then_undo_is_identity():
    pose = Pose(ROTATION, [10.0, -5.0, 3.0])
    points = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(pose.undo(pose.apply(points)), points)


def test_pose_inverse_and_then():
    pose = Pose(ROTATION, [10.0, -5.0, 3.0])
    point = np.array([1.0, 2.0, 3.0])
    assert np.allclose(pose.inverse().apply(pose.apply(point)), point)
    assert np.allclose(pose.then(pose).apply(point), pose.apply(pose.apply(point)))


def test_camera_pixel_ray_round_trip():
    camera = Camera(K=np.array([[800.0, 0, 960], [0, 800.0, 540], [0, 0, 1]]), dist=np.zeros(5),
                    mask=np.ones((1080, 1920), dtype=np.uint8))
    pixels = np.array([[960.0, 540.0], [100.0, 200.0]])
    rays = camera.pixel_to_ray(pixels)
    assert np.allclose(np.linalg.norm(rays, axis=1), 1)
    assert np.allclose(camera.project(50 * rays), pixels, atol=1e-6)
