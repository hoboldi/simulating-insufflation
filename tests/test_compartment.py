import unittest

import numpy as np

from insufflation.compartment import assemble, boxes
from scripts.predict_compartment import correction, pool


class CompartmentTests(unittest.TestCase):
    def test_native_boxes(self):
        ref = np.zeros((13, 15, 20), bool)
        ref[3:9, 6:10, 4:19] = True
        prompts = boxes(ref, [2, 2, 3], [26, 30, 60])
        for axis, prompt in enumerate(prompts):
            bounds = np.array(prompt["box"])
            self.assertEqual(np.diff(bounds, axis=1)[axis, 0], 1)
            self.assertEqual(bounds[axis, 0], [6, 12, 12][axis])
        self.assertEqual(prompts[2]["box"][:2], [[6, 18], [12, 20]])

    def test_pool_offset(self):
        x = np.zeros((10, 11, 17), np.uint8)
        x[2:6, 4:10, 3:12] = 1
        f = np.array([2, 2, 3])
        expected = np.zeros((5, 6, 6), bool)
        expected[1:3, 2:5, 1:4] = True
        result = pool(x[1:, 3:, 1:], np.array([1, 3, 1]), f, expected.shape)
        np.testing.assert_array_equal(result, expected)

    def test_disagreement(self):
        ref = np.zeros((18, 18, 18), bool)
        ref[2:15, 2:15, 2:15] = True
        empty = np.zeros_like(ref)
        point = correction(empty, ref, np.ones(3), np.array([2, 2, 3]), True)
        self.assertEqual(point["ijk"], [16, 16, 24])
        self.assertIsNone(correction(ref, ref, np.ones(3), np.ones(3), True))

    def test_compartment(self):
        body = np.zeros((40, 40, 40), bool)
        body[2:38, 2:38, 2:38] = True
        block = np.zeros_like(body)
        block[9:31, 16:31, 8:32] = True
        hu = np.where(body, 40, -1000)
        hu[11:29, 8:16, 11:29] = -980
        hu[13:17, 16:20, 13:17] = -980
        masks, qc = assemble(hu, body, block, np.array([1., 1., 2.]), np.arange(40) >= 10)
        v, g, c = (masks[k] for k in ("abdominal_viscera", "gas", "inner_wall"))
        self.assertTrue(v[14, 17, 14] and g[14, 12, 14])
        self.assertFalse((v & g).any())
        self.assertFalse(((v | g) & ~c).any())
        self.assertFalse(c[:, :, :10].any())
        self.assertGreater(qc["wall_distance_p05_mm"], 0)
