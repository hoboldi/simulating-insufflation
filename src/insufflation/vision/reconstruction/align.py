"""Make chunks of posed depth maps agree on where the wall is, before they are fused.

Each DA3 chunk is placed by the tracked poses, which are a little off, so chunks that see the same
tissue put it a few mm apart. Where two chunks overlap, the gap between their surfaces should be zero:

    gap = (point of frame a  -  surface point of frame b at the same pixel) . normal of b        [mm]

``solve`` finds the small pose corrections that make these gaps smallest (Gauss-Newton, outliers such
as instruments or moved tissue count little):

    shared   one correction for all frames: hand-eye (rotation, shift in the camera frame) and the
             time offset between tracking and video (``lag``, in video frames, added to the known one)
    chunk    a rotation and a shift per chunk, in the CT

All corrections are held close to zero (``Prior``): the tracked poses stay in charge of where the
reconstruction sits and how big it is. Depths are not rescaled: chunks can also agree at a wrong scale.
"""
from dataclasses import dataclass, replace

import numpy as np
import torch


@dataclass
class PosedDepth:
    """Depth maps of F frames in C chunks."""
    depth: torch.Tensor    # (F, H, W) mm along the optical axis, NaN where unknown
    K: torch.Tensor        # (3, 3) of these (shrunk) depth maps
    history: torch.Tensor  # (F, 2M+1, 4, 4) tracked camera -> CT, M frames earlier ... M frames later
    chunk: torch.Tensor    # (F,) chunk number, 0 ... C-1
    normals: torch.Tensor = None  # (F, H, W, 3) in the camera frame, NaN at depth jumps

    def __post_init__(self):
        if self.normals is None:
            self.normals = torch.cat([normals_of(d, self.K) for d in self.depth.split(64)])

    @property
    def chunks(self):
        return int(self.chunk.max()) + 1

    def subset(self, frames):
        """Only these frames (an index); chunk numbers stay, so corrections still fit."""
        return replace(self, depth=self.depth[frames], history=self.history[frames],
                       chunk=self.chunk[frames], normals=self.normals[frames])


@dataclass
class Prior:
    """How large corrections may reasonably be (one standard deviation)."""
    shared_deg: float = 2.0
    shared_mm: float = 5.0
    lag_frames: float = 3.0
    chunk_deg: float = 1.0
    chunk_mm: float = 3.0


@dataclass
class Correction:
    shared_rot: torch.Tensor   # (3,) rotation vector, rad, camera frame
    shared_mm: torch.Tensor    # (3,)
    lag: torch.Tensor          # () video frames; > 0: the video frame belongs to a later tracking sample
    chunk_rot: torch.Tensor    # (C, 3) about the chunk's mean camera position, CT axes
    chunk_mm: torch.Tensor     # (C, 3)

    @staticmethod
    def zero(data):
        z = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=data.depth.device)
        return Correction(z(3), z(3), z(), z(data.chunks, 3), z(data.chunks, 3))


def rotation(w):
    """Rotation vectors (..., 3) -> matrices (..., 3, 3)."""
    zero = torch.zeros_like(w[..., 0])
    x, y, z = w.unbind(-1)
    return torch.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*w.shape[:-1], 3, 3))


def normals_of(depth, K):
    """Unit surface normals (F, H, W, 3) towards the camera; NaN at the border and at depth jumps."""
    F, H, W = depth.shape
    points = unproject(depth, K)
    normals = torch.full_like(points, torch.nan)
    right, left = points[:, 1:-1, 2:], points[:, 1:-1, :-2]
    down, up = points[:, 2:, 1:-1], points[:, :-2, 1:-1]
    n = torch.cross(down - up, right - left, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True)
    jump = torch.maximum((right - left)[..., 2].abs(), (down - up)[..., 2].abs()) > 0.1 * depth[:, 1:-1, 1:-1]
    n[jump] = torch.nan
    normals[:, 1:-1, 1:-1] = n
    return normals


def unproject(depth, K):
    H, W = depth.shape[-2:]
    v, u = torch.meshgrid(torch.arange(H, device=depth.device), torch.arange(W, device=depth.device), indexing="ij")
    return torch.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)


def camera_to_ct(data, correction, tracked_only=False):
    """Corrected camera -> CT poses (F, 4, 4), and the change per video frame of lag (F, 4, 4)."""
    middle = data.history.shape[1] // 2
    at = (middle + correction.lag).clamp(0, data.history.shape[1] - 1.001)
    low = int(at)
    a, b = data.history[:, low], data.history[:, low + 1]
    change = b - a
    T = a + (at - low) * change
    U, _, Vt = torch.linalg.svd(T[:, :3, :3])  # back to a rotation after the linear mix
    T = T.clone()
    T[:, :3, :3] = U @ Vt
    if tracked_only:
        return T, change
    S = torch.eye(4, dtype=T.dtype, device=T.device)
    S[:3, :3], S[:3, 3] = rotation(correction.shared_rot), correction.shared_mm
    T = T @ S
    R, pivot = rotation(correction.chunk_rot)[data.chunk], chunk_pivots(data)[data.chunk]
    out = T.clone()
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = (R @ (T[:, :3, 3] - pivot)[..., None])[..., 0] + pivot + correction.chunk_mm[data.chunk]
    return out, change


def chunk_pivots(data):
    """Mean tracked camera position of each chunk (C, 3)."""
    centre = data.history[:, data.history.shape[1] // 2, :3, 3]
    total = torch.zeros(data.chunks, 3, dtype=centre.dtype, device=centre.device).index_add_(0, data.chunk, centre)
    return total / torch.bincount(data.chunk, minlength=data.chunks).clamp(min=1)[:, None]


def overlapping_pairs(data, per_frame=24, min_share=0.25, same_chunk=False, seed=0):
    """Frame pairs (P, 2) of different chunks that see the same tissue (at the tracked poses): at most
    per_frame random partners for each frame."""
    T, _ = camera_to_ct(data, Correction.zero(data))
    F = len(data.depth)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    found = []
    for a in torch.arange(F, device=T.device).split(32):
        ia, ib = torch.meshgrid(a, torch.arange(F, device=T.device), indexing="ij")
        keep = ((data.chunk[ia] == data.chunk[ib]) == same_chunk) & (ia != ib)
        pairs = torch.stack([ia[keep], ib[keep]], 1)
        if len(pairs):
            m = match(data, T, pairs, pixels=pixel_grid(data, 24))
            found.append(pairs[m["ok"].float().mean(1) > min_share])
    pairs = torch.cat(found) if found else torch.zeros((0, 2), dtype=torch.long, device=T.device)
    pairs = pairs[torch.randperm(len(pairs), generator=generator).to(pairs.device)]
    order = torch.argsort(pairs[:, 0], stable=True)
    pairs = pairs[order]
    first = torch.searchsorted(pairs[:, 0].contiguous(), pairs[:, 0].contiguous())
    return pairs[torch.arange(len(pairs), device=pairs.device) - first < per_frame]


def pixel_grid(data, step):
    """Every step-th pixel (N, 2) as (v, u)."""
    H, W = data.depth.shape[1:]
    v, u = torch.meshgrid(torch.arange(step // 2, H, step), torch.arange(step // 2, W, step), indexing="ij")
    return torch.stack([v.ravel(), u.ravel()], 1).to(data.depth.device)


def match(data, T, pairs, pixels, max_gap_mm=25.0):
    """Pixels of frame a, moved into frame b: both surface points in the CT, b's normal, and the gap.
    ok: both see a surface there, facing the same way, less than max_gap_mm apart."""
    a, b = pairs[:, 0], pairs[:, 1]
    v, u = pixels[:, 0], pixels[:, 1]
    K = data.K
    da = data.depth[a[:, None], v, u].to(T.dtype)
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], 1).to(T.dtype)
    xa = ray[None] * da[..., None]                                             # in camera a
    Ra, ta, Rb, tb = T[a, :3, :3], T[a, :3, 3], T[b, :3, :3], T[b, :3, 3]
    X = xa @ Ra.transpose(1, 2) + ta[:, None]                                  # in the CT
    in_b = (X - tb[:, None]) @ Rb
    z = in_b[..., 2].clamp(min=1.0)
    ub, vb = K[0, 0] * in_b[..., 0] / z + K[0, 2], K[1, 1] * in_b[..., 1] / z + K[1, 2]
    H, W = data.depth.shape[1:]
    ok = torch.isfinite(ub) & (in_b[..., 2] > 1) & (ub >= 0) & (vb >= 0) & (ub <= W - 1) & (vb <= H - 1)
    ui = torch.where(ok, ub, 0).round().long()
    vi = torch.where(ok, vb, 0).round().long()
    frame = b[:, None].expand_as(ui)
    db = data.depth[frame, vi, ui].to(T.dtype)
    xb = torch.stack([(ui - K[0, 2]) / K[0, 0] * db, (vi - K[1, 2]) / K[1, 1] * db, db], -1)
    nb = data.normals[frame, vi, ui].to(T.dtype)
    na = data.normals[a[:, None], v, u].to(T.dtype)
    P = xb @ Rb.transpose(1, 2) + tb[:, None]
    n = nb @ Rb.transpose(1, 2)
    gap = ((X - P) * n).sum(-1)
    facing = ((na @ Ra.transpose(1, 2)) * n).sum(-1)
    ok = ok & torch.isfinite(gap) & (facing > 0.5) & (gap.abs() < max_gap_mm)
    return {"ok": ok, "gap": gap, "X": X, "P": P, "n": n, "xa": xa, "xb": xb}


def solve(data, pairs, shared=True, lag=True, chunks=True, prior=Prior(), start=None, iterations=12,
          pixel_step=9, outlier_mm=3.0, evidence=30.0, batch=2000):
    """The Correction that closes the gaps over these frame pairs. shared / lag / chunks: what may move.

    evidence: all overlaps of one chunk together count as this many measurements of 2 mm accuracy.
    Pixels and neighbouring frames err together, so counting each one would drown the prior: chunks then
    agree with each other by turning many degrees away from the tracking, and from the truth.
    """
    correction = start or Correction.zero(data)
    C, dtype, device = data.chunks, torch.float64, data.depth.device
    size = 7 + 6 * C
    sigma = torch.cat([torch.full((3,), np.radians(prior.shared_deg)), torch.full((3,), prior.shared_mm),
                       torch.tensor([prior.lag_frames]),
                       torch.tensor([np.radians(prior.chunk_deg)] * 3 + [prior.chunk_mm] * 3).repeat(C)]).to(device, dtype)
    free = torch.zeros(size, dtype=torch.bool, device=device)
    free[:6], free[6], free[7:] = shared, lag, chunks
    pixels, pivots = pixel_grid(data, pixel_step), chunk_pivots(data)
    touching = torch.bincount(data.chunk[pairs].ravel(), minlength=C).to(dtype)  # frame pairs per chunk
    pair_weight = evidence / 2.0 ** 2 / (touching[data.chunk[pairs[:, 0]]] * touching[data.chunk[pairs[:, 1]]]).sqrt()
    for _ in range(iterations):
        T, change = camera_to_ct(data, correction)
        A = torch.zeros(size * size, dtype=dtype, device=device)
        g = torch.zeros(size, dtype=dtype, device=device)
        for some, w in zip(pairs.split(batch), pair_weight.split(batch)):
            m = match(data, T, some, pixels)
            ok, (a, b) = m["ok"], some.T
            weight = ok / (1 + (torch.where(ok, m["gap"], 0) / outlier_mm) ** 2)   # Cauchy: outliers count little
            weight = weight * w[:, None] / ok.sum(1, keepdim=True).clamp(min=20)
            n = m["n"]
            # how the gap changes: + with the point of a, - with the surface point of b
            na, nb = n @ T[a, :3, :3], n @ T[b, :3, :3]                          # normal in each camera
            J_rot = torch.cross(m["xa"], na, dim=-1) - torch.cross(m["xb"], nb, dim=-1)
            J_shift = na - nb
            J_lag = ((m["xa"] @ change[a, :3, :3].transpose(1, 2) + change[a, None, :3, 3]
                      - m["xb"] @ change[b, :3, :3].transpose(1, 2) - change[b, None, :3, 3]) * n).sum(-1, keepdim=True)
            Ja = torch.cat([torch.cross(m["X"] - pivots[data.chunk[a]][:, None], n, dim=-1), n], -1)
            Jb = -torch.cat([torch.cross(m["P"] - pivots[data.chunk[b]][:, None], n, dim=-1), n], -1)
            J = torch.nan_to_num(torch.cat([J_rot, J_shift, J_lag, Ja, Jb], -1))  # (P, N, 19)
            r = torch.where(ok, m["gap"], 0)
            block = torch.einsum("pni,pn,pnj->pij", J, weight, J)
            side = torch.einsum("pni,pn,pn->pi", J, weight, r)
            base = torch.arange(6, device=device)
            where = torch.cat([torch.arange(7, device=device).expand(len(some), 7),
                               7 + 6 * data.chunk[a][:, None] + base, 7 + 6 * data.chunk[b][:, None] + base], 1)
            A.index_add_(0, (where[:, :, None] * size + where[:, None, :]).ravel(), block.ravel())
            g.index_add_(0, where.ravel(), side.ravel())
        x = torch.cat([correction.shared_rot, correction.shared_mm, correction.lag[None],
                       torch.cat([correction.chunk_rot, correction.chunk_mm], 1).ravel()])
        A = A.view(size, size) + torch.diag(sigma ** -2)
        g = g + x / sigma ** 2
        step = torch.zeros(size, dtype=dtype, device=device)
        step[free] = -torch.linalg.solve(A[free][:, free], g[free])
        x = x + step
        per_chunk = x[7:].view(C, 6)
        limit = data.history.shape[1] // 2 - 1
        correction = Correction(x[:3], x[3:6], x[6].clamp(-limit, limit), per_chunk[:, :3], per_chunk[:, 3:])
        if (step / sigma).abs().max() < 1e-3:
            break
    return correction


def measure_gaps(data, pairs, correction, pixel_step=9, batch=2000):
    """Per frame pair: the median signed gap (how far apart its two walls are) and the median
    absolute gap per pixel (shape differences included), mm. NaN where too little overlaps."""
    T, _ = camera_to_ct(data, correction)
    pixels, offset, spread = pixel_grid(data, pixel_step), [], []
    for some in pairs.split(batch):
        m = match(data, T, some, pixels)
        gap = torch.where(m["ok"] & (m["ok"].sum(1, keepdim=True) >= 20), m["gap"], torch.nan)
        offset.append(gap.nanmedian(1).values)
        spread.append(gap.abs().nanmedian(1).values)
    if not offset:
        return np.zeros(0), np.zeros(0)
    return torch.cat(offset).cpu().numpy(), torch.cat(spread).cpu().numpy()
