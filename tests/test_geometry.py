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


def test_pose_as_matrix_matches_apply():
    pose = Pose(ROTATION, [10.0, -5.0, 3.0])
    points = np.random.default_rng(1).normal(size=(4, 3))
    homogeneous = np.hstack([points, np.ones((4, 1))])
    assert np.allclose((pose.as_matrix() @ homogeneous.T).T[:, :3], pose.apply(points))


def test_undistorted_image_is_a_pinhole_image():
    """A bright dot at the distorted pixel of a 3D point lands at K @ point / z after undistort."""
    import cv2
    K = np.array([[1200.0, 0, 960], [0, 1200.0, 540], [0, 0, 1]])
    camera = Camera(K=K, dist=np.array([-0.2, -0.01, 0, 0, 0.06]), mask=np.full((1080, 1920), 255, np.uint8))
    point = np.array([-30.0, 20.0, 60.0])  # off-centre, where distortion is strong
    u, v = camera.project(point)[0]
    image = np.zeros((1080, 1920), np.float32)
    cv2.circle(image, (int(round(u)), int(round(v))), 3, 1.0, -1)
    undistorted = camera.undistort(image)
    rows, columns = np.nonzero(undistorted > 0.5)
    expected = K @ (point / point[2])
    assert abs(columns.mean() - expected[0]) < 1.5 and abs(rows.mean() - expected[1]) < 1.5
    assert np.allclose(camera.pinhole().K, K) and not camera.pinhole().dist.any()


def test_depth_map_round_trip_on_a_tilted_plane():
    from insufflation.geometry.depth import depth_along_rays, depth_map_to_points
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    v, u = np.mgrid[0:480, 0:640]
    # plane z = 80 + 0.1 * X  ->  z = 80 / (1 - 0.1 * (u - cx) / fx)
    depth = 80 / (1 - 0.1 * (u - 320) / 500)
    pixels, points = depth_map_to_points(depth, K, stride=7)
    assert np.allclose(points[:, 2], 80 + 0.1 * points[:, 0])
    rays = points / np.linalg.norm(points, axis=1, keepdims=True)
    assert np.allclose(depth_along_rays(depth, K, rays), points[:, 2], rtol=1e-3)
    assert np.isnan(depth_along_rays(depth, K, [[0, 0, -1.0]]))[0]  # behind the camera


def test_compare_depths_sees_a_scale_error():
    from insufflation.vision.depth.scale import compare_depths, scale_to
    reference = np.random.default_rng(2).uniform(40, 120, 1000)
    stats = compare_depths(1.2 * reference, reference)
    assert stats["median_ratio"] == 1.2 and stats["abs_rel_after_scaling"] == 0
    assert np.isclose(scale_to(1.2 * reference, reference), 1 / 1.2)

