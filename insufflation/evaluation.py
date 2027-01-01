"""Bano-style forward surface distances. All coordinates in LPS mm."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from .registration import apply

STRUCTURES = ("skin", "inner_wall", "abdominal_viscera")
CANDIDATES = ("refined", "nninteractive", "fallback")
SEED = 413


def select(policy, requested):
    name = policy["primary"] if requested == "primary" else requested
    if name not in CANDIDATES or name not in policy["candidates"]:
        raise ValueError("No such designated candidate. Select an available variant explicitly.")
    return name


def candidate(root, case, requested):
    root = Path(root)
    policy = json.loads((root / "protocol/selection.json").read_text())[case]
    mode = select(policy, requested)
    folder = root / "ground_truth" / case / mode
    qc = json.loads((folder / "qc.json").read_text())
    reg = json.loads((root / "registration" / case / "step5_start/registration.json").read_text())
    if (qc["case"] != case or reg["case"] != case or qc["mode"] != mode
            or qc["grid"] != reg["grids"]["post"] or qc["surface_frame"] != "pre LPS mm"
            or not np.array_equal(qc["T_post_to_pre"], reg["T_post_to_pre"])):
        raise ValueError("Candidate provenance, frame or registration mismatch")
    return folder, qc, reg, policy


def valid_faces(vertices, faces, excluded):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices)
            or excluded.shape != (len(vertices),) or excluded.dtype != bool):
        raise ValueError("Invalid vertex, face or exclusion array")
    f = faces[~excluded[faces].any(axis=1)]
    if not len(f):
        raise ValueError("No eligible faces")
    return f


def dense_cloud(vertices, faces, excluded):
    f = valid_faces(vertices, faces, excluded)
    mesh = trimesh.Trimesh(vertices, f, process=False)
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError("No positive target area")
    sampled = trimesh.sample.sample_surface(mesh, int(np.ceil(mesh.area)), seed=SEED)[0]
    return np.vstack((vertices[np.unique(f)], sampled))


def target_mesh(folder, name):
    if name not in STRUCTURES:
        raise ValueError("Unknown structure or alignment")
    with np.load(folder / "candidate_surfaces.npz") as s, np.load(folder / "cut_vertices.npz") as flags:
        excluded = flags[name + "_cut_v"]
        if name != "skin":
            with np.load(folder / "pelvic_vertices.npz") as pelvic:
                excluded |= pelvic[name + "_pelvic_v"]
        return s[name + "_v"], s[name + "_f"], excluded


def load_target(folder, name, transform, alignment):
    if alignment not in ("rigid", "identity"):
        raise ValueError("Unknown alignment")
    pts = dense_cloud(*target_mesh(folder, name))
    return pts if alignment == "rigid" else apply(np.linalg.inv(transform), pts)


def covered(points, grid):
    idx = apply(np.linalg.inv(np.array(grid["affine"])), points)
    hi = np.array(grid["shape"]) - 1
    margin = 20 / grid["affine"][2][2]
    return ((idx >= 0) & (idx <= hi)).all(axis=1) & (idx[:, 2] >= margin) & (idx[:, 2] <= hi[2]-margin)


def common_roi(points, reg, pre_range, pelvic_z, internal):
    lo, hi = pre_range
    ok = (points[:, 2] >= lo + (5 if internal else 0)) & (points[:, 2] <= hi)
    ok &= covered(points, reg["grids"]["pre"])
    post_native = apply(np.linalg.inv(reg["T_post_to_pre"]), points)
    for post in (points, post_native):
        ok &= covered(post, reg["grids"]["post"])
        if internal:
            ok &= post[:, 2] >= pelvic_z + 5
    return ok


def measure(vertices, faces, excluded, roi, target, workers=1):
    f = valid_faces(vertices, faces, excluded)
    eligible = np.zeros(len(vertices), bool)
    eligible[np.unique(f)] = True
    eligible &= roi
    if not eligible.any() or not len(target):
        raise ValueError("No eligible comparison points")
    return distances(vertices, eligible, cKDTree(target), workers)


def distances(vertices, eligible, tree, workers=1):
    if not eligible.any():
        raise ValueError("No eligible comparison points")
    errors = np.full(len(vertices), np.nan)
    d = tree.query(vertices[eligible], workers=workers)[0]
    errors[eligible] = d
    stats = dict(n=len(d), n_total=len(vertices), coverage=len(d)/len(vertices),
                 mean=float(d.mean()), sd=float(d.std(ddof=0)), target_points=tree.n)
    stats.update(zip(("min", "q1", "median", "q3", "p95", "max"),
                     np.percentile(d, [0, 25, 50, 75, 95, 100], method="linear").tolist()))
    return stats, errors, eligible
