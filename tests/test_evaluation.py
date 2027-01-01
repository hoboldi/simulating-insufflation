import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from insufflation.evaluation import STRUCTURES, common_roi, dense_cloud, load_target, measure, select
from scripts.compare_evaluation import sensitivity
from scripts.evaluate import RUNS


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0.,0.,0.],[8.,0.,0.],[0.,8.,0.],[8.,8.,0.]])
        self.f = np.array([[0,1,2],[2,1,3]])
        self.cut = np.zeros(4, bool)

    def test_candidate_designation(self):
        policy = dict(primary=None, candidates=["nninteractive", "fallback"])
        with self.assertRaises(ValueError):
            select(policy, "primary")
        self.assertEqual(select(policy, "fallback"), "fallback")
        policy.update(primary="refined", candidates=["refined","fallback"])
        self.assertEqual(select(policy, "primary"), "refined")

    def test_distance_and_exclusion(self):
        pts = dense_cloud(self.v, self.f, self.cut)
        np.testing.assert_array_equal(pts, dense_cloud(self.v, self.f, self.cut))
        self.assertEqual(len(pts), 68)
        stats, d, valid = measure(self.v+[0,0,5], self.f, self.cut,
                                  np.array([True,False,True,True]), pts)
        self.assertTrue(np.isnan(d[1]))
        self.assertEqual(stats["n"], 3)
        self.assertEqual(stats["sd"], 0.)
        np.testing.assert_array_equal(d[valid], 5.)
        self.assertEqual(stats["q3"], 5.)

    def test_target_caps_and_identity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            t = np.eye(4)
            t[:3, 3] = [3., 5., -4.]
            np.savez(folder/"candidate_surfaces.npz", inner_wall_v=self.v+t[:3,3], inner_wall_f=self.f)
            np.savez(folder/"cut_vertices.npz", inner_wall_cut_v=self.cut)
            np.savez(folder/"pelvic_vertices.npz", inner_wall_pelvic_v=[True,False,False,False])
            pts = load_target(folder, "inner_wall", t, "identity")
            self.assertEqual(len(pts), 35)
            np.testing.assert_allclose(pts[:3], self.v[1:])
            np.testing.assert_allclose(pts+t[:3,3], load_target(folder,"inner_wall",t,"rigid"))

    def test_common_roi(self):
        grid = dict(shape=[101]*3, affine=np.eye(4).tolist())
        t = np.eye(4)
        t[2,3] = 4.
        reg = dict(grids=dict(pre=grid,post=grid),T_post_to_pre=t)
        points = np.array([[5.,5.,z] for z in [19,22,25,34,50,81]])
        np.testing.assert_array_equal(common_roi(points, reg, [10,90],25,True),
                                      [False,False,False,True,True,False])
        np.testing.assert_array_equal(common_roi(points, reg, [10,90],25,False),
                                      [False,False,True,True,True,False])

    def test_no_silent_empty(self):
        with self.assertRaises(ValueError):
            measure(self.v,self.f,self.cut,self.cut,self.v)
        with self.assertRaises(ValueError):
            dense_cloud(self.v,self.f,~self.cut)

    def test_sensitivity_preserves_rank_changes_and_signed_deltas(self):
        def arm(values):
            return {
                run: {name: {"forward": {"mean": mean}, "improvement_mm": 4 - mean}
                      for name in STRUCTURES}
                for run, mean in zip(RUNS[:3], values)
            }

        summary = {
            "selection": {"primary": "refined"},
            "results": {
                "refined": {"rigid": arm([3, 2, 1]), "identity": arm([2, 3, 1])},
                "fallback": {"rigid": arm([6, 2, 1]), "identity": arm([7, 2, 1])},
            },
        }
        check = sensitivity(summary)["skin"]
        self.assertFalse(check["stable_ranking"])
        self.assertFalse(check["consistently_beats_baseline"]["nw_tied"])
        fallback = check["cells"]["fallback/identity"]
        self.assertEqual(fallback["delta_from_primary_rigid_mm"]["nw_tied"], 4)
        self.assertEqual(fallback["delta_from_same_candidate_rigid_mm"]["nw_tied"], 1)
