import unittest

import numpy as np
from scipy import ndimage as ndi

from insufflation.refinement import constrain, locate, prompts, reconnect, skin_cleanup


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((90, 60, 64), bool)
        self.body[5:55, 5:55, 5:59] = True
        self.sp = np.array([1., 1., 1.5])
        self.empty = np.zeros_like(self.body)

    def test_external_branch(self):
        body = self.body.copy()
        body[55:85, 30:33, 25:28] = True
        clean = skin_cleanup(body, self.empty, self.sp)
        self.assertTrue(clean[self.body].all())
        self.assertFalse(clean[80, 31, 26])
        self.assertTrue(skin_cleanup(body, body, self.sp)[80, 31, 26])

    def test_reconnect(self):
        cut = self.body.copy()
        cut[44:48] = False
        keep = reconnect(self.body, cut, cut)
        self.assertTrue(keep[cut].all())
        self.assertFalse((keep & ~self.body).any())
        self.assertEqual(ndi.label(keep)[1], 1)

    def test_organ_protection_and_no_remote_retraction(self):
        wall = self.empty.copy()
        wall[5:22, 5:55, 5:59] = True
        kidney = self.empty.copy()
        kidney[9:17, 15:26, 19:25] = True
        labels = {"24":wall, "23":self.empty, "protect":kidney, "spine":self.empty}
        hu = np.zeros_like(wall, dtype=int)
        ps = prompts(self.body, labels, hu, self.sp, np.ones(3, int), 22)
        self.assertTrue(ps)
        for p in ps:
            self.assertFalse(p["positive"])
            self.assertFalse(kidney[tuple(p["ijk"])])
        result = constrain(self.body, self.empty, labels, kidney, self.empty, self.empty, hu, self.sp)
        self.assertTrue(result[kidney].all())
        self.assertTrue(result[40, 35, 23])
        self.assertFalse(result[7, 35, 23])

    def test_location(self):
        stride = np.array([2, 2, 3])
        stats = locate(self.body, stride, self.sp)
        self.assertTrue(self.body[tuple(stats["peak"] // stride)])
        self.assertAlmostEqual(stats["ml"], self.body.sum() * .0015)
        self.assertIsNone(locate(self.empty, stride, self.sp)["peak"])
