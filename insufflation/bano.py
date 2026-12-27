"""Shared helpers for the Bano 2012 reproduction (Phase 1, track A): config, output paths, cached volumes.

Every stage reads `configs/bano_case03.yaml` and exchanges data through files in `out_dir`
(npz / npy / json), so the separate environments (uv, nnInteractive, SOFA, CGAL) do not need
to import each other. Only numpy and pyyaml are required here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "bano_case03.yaml"

# Region labels used everywhere in track A
BACKGROUND, WALL, DIAPHRAGM, ABDO, THORAX = 0, 1, 2, 3, 4
REGION_NAMES = {WALL: "wall", DIAPHRAGM: "diaphragm", ABDO: "abdominal_viscera", THORAX: "thoracic_viscera"}
REGION_COLORS = {  # RGB
    WALL: (90, 200, 120),
    DIAPHRAGM: (240, 200, 40),
    ABDO: (230, 85, 60),
    THORAX: (70, 160, 230),
}


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def load_config(path: str | Path | None = None) -> dict:
    """Load the config and merge the case's local values from docs/local/<name>.local.yaml (gitignored; holds
    coordinates read from the scans, e.g. the pelvic limit, which do not go into the public repo)."""
    path = Path(path or os.environ.get("BANO_CONFIG") or DEFAULT_CONFIG)  # BANO_CONFIG: case of a whole job chain
    path = path if path.is_absolute() else REPO_ROOT / path
    cfg = yaml.safe_load(path.read_text())
    local = REPO_ROOT / "docs" / "local" / f"{path.stem}.local.yaml"
    if local.is_file():
        _merge(cfg, yaml.safe_load(local.read_text()) or {})
        cfg["_local"] = str(local)
    else:
        print(f"note: no local config {local} (pelvic limit and other case coordinates not set)")
    cfg["_path"] = str(path)
    return cfg


def out_dir(cfg: dict) -> Path:
    p = REPO_ROOT / cfg["out_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def sub(cfg: dict, *parts: str) -> Path:
    p = out_dir(cfg).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


class Grid:
    """Axis-aligned voxel grid: index [i, j, k] -> LPS mm = origin + index * spacing."""

    def __init__(self, shape, spacing, origin):
        self.shape = tuple(int(x) for x in shape)
        self.spacing = np.asarray(spacing, float)
        self.origin = np.asarray(origin, float)

    def to_lps(self, ijk):
        return np.asarray(ijk, float) * self.spacing + self.origin

    def to_index(self, p):
        return (np.asarray(p, float) - self.origin) / self.spacing

    def downsampled(self, factor) -> "Grid":
        f = np.asarray(factor)
        shape = [len(range(0, n, int(ff))) for n, ff in zip(self.shape, f)]
        return Grid(shape, self.spacing * f, self.origin)

    def as_dict(self):
        return {"shape": list(self.shape), "spacing": self.spacing.tolist(), "origin": self.origin.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["shape"], d["spacing"], d["origin"])


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_json_default))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def load_ct_cache(cfg: dict, phase: str, mmap: bool = True) -> tuple[np.ndarray, Grid]:
    """Cached CT (int16 HU, [i,j,k] = L,P,S) written by scripts/bano_prepare.py."""
    d = out_dir(cfg) / "cache"
    grid = Grid.from_dict(json.loads((d / f"ct_{phase}.json").read_text()))
    return np.load(d / f"ct_{phase}.npy", mmap_mode="r" if mmap else None), grid


def load_work(cfg: dict, phase: str) -> dict:
    """Downsampled work-grid volumes of one phase (ct, body, labels ...), see bano_prepare.py."""
    z = np.load(out_dir(cfg) / "cache" / f"work_{phase}.npz")
    out = {k: z[k] for k in z.files}
    out["grid"] = Grid(out.pop("shape"), out.pop("spacing"), out.pop("origin"))
    return out


def largest_face_component(faces: np.ndarray) -> np.ndarray:
    """Faces of the largest edge-connected component of a triangle set (scipy imported lazily).

    Used for the skin of the tied mesh: a few crack faces that are not classified as slit faces would otherwise
    end up in the skin as tiny pieces inside the body (found in the evaluation of case 03)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    faces = np.asarray(faces)
    if len(faces) == 0:
        return faces
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    fid = np.tile(np.arange(len(faces)), 3)
    _, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel()
    # faces sharing an edge: link every face to the first face that has this edge
    first = np.full(inv.max() + 1, -1)
    order = np.argsort(inv, kind="stable")
    first_idx = np.unique(inv[order], return_index=True)[1]
    first[inv[order][first_idx]] = fid[order][first_idx]
    a, b = fid, first[inv]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(faces), len(faces)))
    _, lab = connected_components(g, directed=False)
    return faces[lab == np.argmax(np.bincount(lab))]
