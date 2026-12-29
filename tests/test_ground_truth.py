import unittest

import numpy as np

from insufflation.data import CTVolume
from insufflation.ground_truth import candidates, extract


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((20, 25, 30), bool)
        self.mask[2:12, 4:18, 8:23] = True
        self.sp = np.array([.5, 1.5, 2.])
        self.origin = np.array([-45., 33., 102.])

    def test_padded_physical_box(self):
        v, f, cut, qc = extract(self.mask, self.sp, self.origin, np.eye(4))
        np.testing.assert_allclose(v.min(0), self.origin + [1.5, 3.5, 7.5] * self.sp)
        np.testing.assert_allclose(v.max(0), self.origin + [11.5, 17.5, 22.5] * self.sp)
        self.assertTrue(qc["watertight"] and qc["winding_consistent"])
        self.assertAlmostEqual(qc["mesh_ml"], qc["voxel_ml"], delta=.06)
        self.assertFalse(cut.any())
        self.assertTrue(f.min() >= 0 and f.max() < len(v))

    def test_rotation_translation_cut(self):
        self.mask[:2, 4:18, 8:23] = True
        t = np.array([[0, -1, 0, 7], [1, 0, 0, 2], [0, 0, 1, -3], [0, 0, 0, 1]])
        v, f, cut, qc = extract(self.mask, self.sp, self.origin, t)
        self.assertTrue(cut.any())
        np.testing.assert_allclose(v[cut, 1], 2 + self.origin[0] - self.sp[0] / 2)
        self.assertEqual(qc["cut_faces"], cut[f].any(1).sum())
        self.assertAlmostEqual(v[:, 0].max(), 7 - self.origin[1] - 3.5 * self.sp[1])

    def test_missing_and_invalid(self):
        for sp, t in ((-self.sp, np.eye(4)), (self.sp, np.diag([-1, 1, 1, 1])),
                      (self.sp, np.diag([2, 1, 1, 1]))):
            with self.assertRaises(ValueError):
                extract(self.mask, sp, self.origin, t)
        with self.assertRaises(ValueError):
            extract(~np.ones_like(self.mask), self.sp, self.origin, np.eye(4))

    def test_incomplete_candidates(self):
        data = np.where(self.mask, 50, -1000)
        ct = CTVolume(data, np.ones(3) * 1.5, self.origin, "test")
        self.assertEqual(set(candidates(ct)[0]), {"skin"})
        data[4:9, 6:11, 12:15] = -1000
        masks, _, _ = candidates(ct)
        self.assertEqual(set(masks), {"skin", "gas"})
        self.assertTrue(np.all(masks["skin"][masks["gas"]]))

    def test_mask_overlay_axes(self):
        from insufflation.ground_truth_viewer import mask_plane
        m = np.zeros((5, 6, 8), bool)
        m[2, 3, 5] = True
        stride = np.array([3, 2, 1])
        for axis in range(3):
            idx = [6, 6, 5]
            sl = mask_plane(m, stride, axis, idx.pop(axis), (14, 12, 8))
            self.assertTrue(sl[tuple(idx)])
            self.assertFalse(sl[0, 0])
