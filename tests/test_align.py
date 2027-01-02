"""Chunk alignment on a synthetic wavy wall: known pose errors must be found again."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from insufflation.vision.reconstruction.align import (Correction, PosedDepth, Prior, camera_to_ct, measure_gaps,
                                                      overlapping_pairs, rotation, solve)

K = torch.tensor([[75.0, 0, 60], [0, 75.0, 34], [0, 0, 1]], dtype=torch.float64)
H, W = 68, 120


def wall(x, y):
    return 80 + 8 * torch.sin(x / 11) + 7 * torch.cos(y / 9) + 5 * torch.sin((x + y) / 17)


def render(T):
    """Depth (F, H, W) of the wall z = wall(x, y) seen from camera -> world poses T."""
    v, u = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1).double()
    d = torch.einsum("fij,hwj->fhwi", T[:, :3, :3], ray)
    depth = torch.full(d.shape[:3], 60.0, dtype=torch.float64)
    for _ in range(60):
        p = T[:, None, None, :3, 3] + d * depth[..., None]
        depth = depth + 0.6 * (wall(p[..., 0], p[..., 1]) - p[..., 2]) / d[..., 2]
    return depth


def scene(chunks=8, frames=4, reach=5, seed=0):
    """True camera paths, one smooth one per chunk, as a pose history (reach samples either side)."""
    rng = np.random.default_rng(seed)
    start = torch.tensor(rng.uniform(-18, 18, (chunks, 3)) * [1, 1, 0.5])
    speed = torch.tensor(rng.uniform(-1, 1, (chunks, 3)))
    tilt, spin = torch.tensor(rng.uniform(-0.25, 0.25, (chunks, 3))), torch.tensor(rng.uniform(-0.01, 0.01, (chunks, 3)))
    t = torch.arange(frames)[:, None] * 8 + torch.arange(-reach, reach + 1)[None]
    history = torch.eye(4, dtype=torch.float64).repeat(chunks, frames, 2 * reach + 1, 1, 1)
    history[..., :3, :3] = rotation(tilt[:, None, None] + spin[:, None, None] * t[None, ..., None])
    history[..., :3, 3] = start[:, None, None] + speed[:, None, None] * t[None, ..., None]
    return history.flatten(0, 1), torch.arange(chunks).repeat_interleave(frames)


def test_same_poses_leave_no_gap():
    history, chunk = scene()
    data = PosedDepth(render(history[:, 5]), K, history, chunk)
    pairs = overlapping_pairs(data)
    offset, _ = measure_gaps(data, pairs, Correction.zero(data))
    assert len(pairs) > 50 and np.nanmedian(np.abs(offset)) < 0.1


def test_chunk_pose_errors_are_removed():
    history, chunk = scene()
    depth = render(history[:, 5])
    rng = np.random.default_rng(1)
    wrong = history.clone()
    wrong[:, :, :3, 3] += torch.tensor(rng.normal(0, 3, (8, 3)))[chunk][:, None]
    wrong[:, :, :3, :3] = rotation(torch.tensor(rng.normal(0, 0.015, (8, 3))))[chunk][:, None] @ wrong[:, :, :3, :3]
    data = PosedDepth(depth, K, wrong, chunk)
    pairs = overlapping_pairs(data)
    before, _ = measure_gaps(data, pairs, Correction.zero(data))
    after, _ = measure_gaps(data, pairs, solve(data, pairs, shared=False, lag=False))
    assert np.nanmedian(np.abs(before)) > 1.5
    assert np.nanmedian(np.abs(after)) < 0.25 * np.nanmedian(np.abs(before))


def test_shared_hand_eye_error_and_lag_are_found():
    history, chunk = scene(chunks=14, reach=8)
    true_rot, true_mm, true_lag = torch.tensor([0.02, -0.015, 0.01]).double(), torch.tensor([2.0, -1.5, 1.0]).double(), 2
    S = torch.eye(4, dtype=torch.float64)
    S[:3, :3], S[:3, 3] = rotation(true_rot), true_mm
    data = PosedDepth(render(history[:, 8 + true_lag] @ S), K, history, chunk)
    pairs = overlapping_pairs(data)
    found = solve(data, pairs, chunks=False, prior=Prior(shared_deg=20, shared_mm=50, lag_frames=30), iterations=25)
    assert np.degrees(float((found.shared_rot - true_rot).norm())) < 0.3
    assert (found.shared_mm - true_mm).norm() < 0.6
    assert abs(float(found.lag) - true_lag) < 0.3
    assert torch.allclose(camera_to_ct(data, Correction.zero(data))[0], history[:, 8], atol=1e-9)
