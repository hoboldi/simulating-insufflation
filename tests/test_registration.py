import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from insufflation.data import CTVolume
from insufflation.registration import apply, icp, rigid, skeletal_regions


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(12).normal(size=(2500, 3)) * [15, 23, 45]
        self.t = np.eye(4)
        self.t[:3, :3] = Rotation.from_euler("xyz", [3, -4, 5], degrees=True).as_matrix()
        self.t[:3, 3] = [20, -8, 11]

    def test_identity(self):
        t, info = icp(self.p, self.p)
        np.testing.assert_allclose(t, np.eye(4), atol=1e-9)
        self.assertTrue(info["converged"])

    def test_inverse(self):
        q = apply(self.t, self.p)
        np.testing.assert_allclose(rigid(q, self.p), np.linalg.inv(self.t), atol=1e-10)
        np.testing.assert_allclose(apply(np.linalg.inv(self.t), q), self.p, atol=1e-10)

    def test_outliers(self):
        x = np.vstack([self.p, self.p[:150] + 250])
        t, info = icp(x, apply(self.t, self.p))
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(t, self.t, atol=.002)
        self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1.)

    def test_physical_coordinates(self):
        v = np.zeros((180, 90, 120), np.int16)
        v[85:96, 55:68, 5:115] = 550
        for i in [30, 150]:
            v[i-6:i+6, 48:65, 10:28] = 500
        ct = CTVolume(v, np.array([.8, 1.4, 2.]), np.array([-110., 45., -300.]), "synthetic")
        for pts in skeletal_regions(ct).values():
            idx = ct.lps_to_index(pts)
            np.testing.assert_allclose(idx, idx.round(), atol=1e-9)
            self.assertTrue((v[tuple(idx.round().astype(int).T)] >= 500).all())

    def test_registered_planes_and_contrast(self):
        from insufflation.registration_viewer import paired_slice
        from scripts.check_registration import contrast_check

        v = (np.arange(12 * 10 * 8).reshape(12, 10, 8) + 100).astype(np.int16)
        sp = np.array([1., 2., 3.])
        pre = CTVolume(v, sp, np.array([20., -30., 5.]), "pre")
        post = CTVolume(v, sp, np.array([18., -32., 2.]), "post")
        t = np.eye(4)
        t[:3, 3] = pre.origin - post.origin
        for axis in range(3):
            a, b = paired_slice(pre, post, t, axis, 4)
            np.testing.assert_allclose(a, b)
            plane = np.take(v, 4, axis=axis)
            self.assertEqual(a[0, 0], plane[0, 0 if axis == 2 else -1])
            self.assertEqual(a[-1, -1], plane[-1, -1 if axis == 2 else 0])
            self.assertFalse(np.array_equal(a, paired_slice(pre, post, np.eye(4), axis, 4)[1]))
        p = pre.index_to_lps(np.array([[4, 4, 4], [6, 5, 5]]))
        check = contrast_check(pre, post, p, t)
        self.assertGreater(check["before"]["mae_hu"], 0)
        self.assertEqual(check["after"]["mae_hu"], 0)

    def test_rotated_slice(self):
        from insufflation.registration_viewer import paired_slice

        v = np.arange(8**3).reshape((8,) * 3)
        pre = CTVolume(v, np.ones(3), np.zeros(3), "pre")
        post = CTVolume(np.rot90(v, -1), np.ones(3), np.zeros(3), "post")
        t = np.array([[0, -1, 0, 7], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        for axis in range(3):
            a, b = paired_slice(pre, post, t, axis, 3)
            np.testing.assert_array_equal(a, b)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            icp(self.p[:3], self.p)
        with self.assertRaises(ValueError):
            rigid(np.ones((10, 3)), np.ones((10, 3)))
        with self.assertRaises(ValueError):
            skeletal_regions(CTVolume(np.zeros((8, 8, 8)), np.array([-1., 1., 1.]), np.zeros(3), "bad"))

    def test_selection_projection(self):
        from insufflation.registration_viewer import draw_selection
        ct = CTVolume(np.zeros((10, 12, 20)), np.array([1., 1., 2.]), np.zeros(3), "test")
        points = np.array([[2, 4, 9], [4, 8, 15], [-10, 4, 9]])
        rgb = np.zeros((12, 10, 3), dtype=np.uint8)
        draw_selection(rgb, points, ct, dict(axis=2, u=0, v=1), 9, [255, 0, 0])
        self.assertEqual(rgb[4, 2, 0], 255)
        self.assertEqual(np.count_nonzero(rgb), 1)
        rgb = np.zeros((20, 10, 3), dtype=np.uint8)
        draw_selection(rgb, points, ct, dict(axis=1, u=0, v=2), 4, [255, 0, 0])
        self.assertEqual(rgb[10, 2, 0], 255)
        self.assertEqual(np.count_nonzero(rgb), 1)

    def test_rolled_selection_audit(self):
        from scripts.inspect_selection import audit
        v = np.zeros((155, 130, 170), np.int16)
        v[84:101, 80:97, 5:165] = 550
        for x, y in ((45, 70), (139, 106)):
            v[x-6:x+6, y-6:y+6, 8:29] = 550
        ct = CTVolume(v, np.ones(3), np.array([-100., -50., 30.]), "synthetic")
        selected = skeletal_regions(ct)
        check = audit(ct, **selected)
        self.assertTrue(check["caudal"])
        self.assertAlmostEqual(check["wing_angle_deg"], 21, delta=2)
        self.assertGreater(check["supported_fraction"], .9)
        shifted = audit(ct, selected["spine"] + [40, 0, 0], selected["pelvis"])
        self.assertLess(shifted["supported_fraction"], .1)
