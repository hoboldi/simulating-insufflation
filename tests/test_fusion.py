"""Voxel fusion and frame chunking on synthetic numbers only (no data needed)."""
import numpy as np

from insufflation.vision.depth.windows import chunk_blocks
from insufflation.vision.reconstruction.fusion import VoxelGrid


def random_frame(rng, n=500):
    points = rng.uniform(-20, 20, size=(n, 3)) + [10, -300, -1400]
    return points, rng.integers(0, 256, size=(n, 3))


def same(a, b):
    assert np.array_equal(a.keys, b.keys)
    for f in ("point_sum", "colour_sum", "weight", "first_s", "last_s"):
        assert np.allclose(getattr(a, f), getattr(b, f))
    assert np.array_equal(a.frames, b.frames)


def test_voxel_holds_mean_position_colour_and_frame_count():
    grid = VoxelGrid(1.0)
    grid.add([[0.2, 0.2, 0.2], [0.6, 0.6, 0.6], [5.5, 0, 0]], [[0, 0, 0], [100, 200, 50], [9, 9, 9]], time_s=3)
    grid.add([[0.4, 0.4, 0.4]], [[200, 100, 250]], time_s=7)
    assert len(grid) == 2
    first = np.flatnonzero((grid.voxel_index() == [0, 0, 0]).all(axis=1))[0]
    assert np.allclose(grid.points()[first], 0.4)
    assert np.array_equal(grid.colours()[first], [100, 100, 100])
    assert grid.frames[first] == 2  # two points of the first frame count once
    assert grid.first_s[first] == 3 and grid.last_s[first] == 7


def test_merging_parts_equals_one_grid(tmp_path):
    rng = np.random.default_rng(0)
    frames = [random_frame(rng) for _ in range(6)]
    whole, a, b = VoxelGrid(2.0), VoxelGrid(2.0), VoxelGrid(2.0)
    for t, (p, c) in enumerate(frames):
        whole.add(p, c, t)
        (a if t < 3 else b).add(p, c, t)
    a.save(tmp_path / "a.npz")
    merged = VoxelGrid.load(tmp_path / "a.npz")
    merged.merge(b)
    len(whole)
    same(whole, merged)


def test_nan_points_are_left_out_and_ply_is_written(tmp_path):
    grid = VoxelGrid(1.0)
    grid.add([[np.nan, 0, 0], [1, 2, 3]], [[1, 2, 3], [4, 5, 6]], time_s=0)
    assert len(grid) == 1
    grid.to_ply(tmp_path / "g.ply")
    data = (tmp_path / "g.ply").read_bytes()
    assert data.startswith(b"ply\n") and data.endswith(np.array([4, 5, 6], np.uint8).tobytes() + np.int32(1).tobytes())


def test_chunk_blocks_cover_every_frame_once_with_spacing():
    frames = np.r_[np.arange(10, 300), np.arange(320, 333), np.arange(400, 402)]  # 3 runs
    blocks = chunk_blocks(frames, size=16, spacing=5, min_size=4)
    chunks = [c for block in blocks for c in block]
    covered = np.sort(np.concatenate(chunks))
    assert np.array_equal(covered, frames)
    first_run = [c for c in chunks if c[0] < 300]
    assert all(np.all(np.diff(c) == 5) for c in first_run)
    assert all(4 <= len(c) <= 19 for c in first_run)   # 290 frames: 3 blocks of 80, tail of 50 alone
    assert max(len(c) for c in first_run) == 16
    short = [c for c in chunks if 320 <= c[0] < 400]  # 13 frames: spacing 3, chunks of 4-5
    assert all(np.all(np.diff(c) == 3) for c in short) and min(len(c) for c in short) >= 4


def test_chunk_blocks_shaped_like_the_depth_windows():
    """16 frames 15 apart (configs/vision/depth_mono.yaml): 15 chunks per block of 240 frames."""
    frames = np.arange(1000, 1720)  # 720 consecutive frames: 3 blocks
    blocks = chunk_blocks(frames, size=16, spacing=15, min_size=4)
    assert len(blocks) == 3 and all(len(block) == 15 for block in blocks)
    chunks = [c for block in blocks for c in block]
    assert all(len(c) == 16 and np.all(np.diff(c) == 15) for c in chunks)
    assert np.array_equal(np.sort(np.concatenate(chunks)), frames)
