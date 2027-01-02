"""TSDF fusion on the synthetic wavy wall of test_align.py."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from insufflation.vision.reconstruction.align import PosedDepth
from insufflation.vision.reconstruction.tsdf import double_wall_share, fuse, to_ply
from test_align import K, render, scene, wall


def error(points):
    p = torch.tensor(points)
    return (wall(p[:, 0], p[:, 1]) - p[:, 2]).abs().numpy()


def test_fused_points_lie_on_the_wall(tmp_path):
    history, chunk = scene()
    data = PosedDepth(render(history[:, 5]).float(), K, history, chunk)
    images = np.full((*data.depth.shape, 3), 200, np.uint8)
    surface = fuse(data, history[:, 5], images)
    assert len(surface.points) > 2000 and np.median(error(surface.points)) < 0.4
    assert (surface.normals[:, 2] < 0).mean() > 0.99          # towards the cameras, which look along +z
    assert np.median(surface.colours) == 200
    to_ply(surface, tmp_path / "s.ply")
    assert (tmp_path / "s.ply").read_bytes().startswith(b"ply\n")


def test_two_copies_of_a_wall_become_one():
    history, chunk = scene()
    shifted = history.clone()
    shifted[:, :, 2, 3] += torch.where(chunk % 2 == 0, 2.5, -2.5)[:, None]   # walls 5 mm apart
    data = PosedDepth(render(history[:, 5]).float(), K, history, chunk)
    one = fuse(data, shifted[:, 5])
    assert double_wall_share(one.points, one.normals) < 0.05
    twice = np.vstack([one.points, one.points - 8 * np.array([0, 0, 1])])     # a real second wall is found
    assert double_wall_share(twice, np.vstack([one.normals] * 2)) > 0.7
