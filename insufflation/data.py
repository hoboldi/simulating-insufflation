"""Loading one ATLAS porcine case: CT volumes, body meshes and h5 metadata.

Format reference: README.md in the dataset root (re-read it, it is refreshed with every export).
All CT data lives in DICOM patient space (LPS, mm). Volumes here are axis-aligned
(diagonal `space directions`), which `CTVolume` asserts.
"""

from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import h5py
import nrrd
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]


def _atlas_root() -> Path:
    """Dataset root from env var ATLAS_ROOT, else from the gitignored `.env` in the repo root.

    The cluster path is kept out of git. Copy `.env.example` to `.env` and fill it in.
    """
    value = os.environ.get("ATLAS_ROOT")
    env_file = REPO_ROOT / ".env"
    if not value and env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, sep, val = line.strip().partition("=")
            if sep and key.strip() == "ATLAS_ROOT":
                value = val.strip().strip('"').strip("'")
    if not value:
        raise RuntimeError(f"ATLAS_ROOT not set: export it or put ATLAS_ROOT=... into {env_file} (see .env.example)")
    return Path(value)


ATLAS_ROOT = _atlas_root()

# Outside the scan field of view the volumes hold this value (padding, not tissue).
PADDING_HU = -8192
# Display/threshold range. Values above ~3000 are metal, below -1024 padding.
HU_CLIP = (-1024, 3000)

Phase = Literal["pre", "post"]


@dataclass
class CTVolume:
    """CT in HU, int16, indexed [i, j, k] along L, P, S (as stored in the NRRD)."""

    data: np.ndarray
    spacing: np.ndarray  # (3,) mm per voxel along i, j, k
    origin: np.ndarray  # (3,) LPS mm of voxel (0, 0, 0)
    name: str

    @property
    def affine(self) -> np.ndarray:
        """4x4 voxel index -> LPS mm."""
        a = np.eye(4)
        a[:3, :3] = np.diag(self.spacing)
        a[:3, 3] = self.origin
        return a

    def index_to_lps(self, ijk: np.ndarray) -> np.ndarray:
        return np.asarray(ijk) * self.spacing + self.origin

    def lps_to_index(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) - self.origin) / self.spacing

    @property
    def extent_mm(self) -> np.ndarray:
        return np.array(self.data.shape) * self.spacing


class Case:
    """One case, e.g. Case("211116_animal_trial_10")."""

    def __init__(self, case_id: str, root: Path = ATLAS_ROOT):
        self.case_id = case_id
        self.dir = root / case_id / f"{case_id}_training"
        if not self.dir.is_dir():
            raise FileNotFoundError(self.dir)
        self.h5_path = self.dir / f"{case_id}.h5"
        self.ct_dir = self.dir / "ct"
        self.ct_manifest = json.loads((self.ct_dir / "ct.json").read_text())

    # ---- CT -------------------------------------------------------------

    def _series(self, phase: Phase) -> dict:
        key = {"pre": "pre_insufflation", "post": "post_insufflation"}[phase]
        name = self.ct_manifest[key]
        return next(s for s in self.ct_manifest["series"] if s["name"] == name)

    def ct_path(self, phase: Phase) -> Path:
        return self.ct_dir / self._series(phase)["volume"]

    def mesh_path(self, phase: Phase) -> Path:
        return self.ct_dir / self._series(phase)["mesh"]

    def ct_header(self, phase: Phase) -> dict:
        return nrrd.read_header(str(self.ct_path(phase)))

    def load_ct(self, phase: Phase) -> CTVolume:
        """Load a CT as int16, clipped to HU_CLIP (padding -8192 becomes -1024).

        Memory: the NRRD is int32 on disk, so loading peaks at roughly 3x the int16 size
        (~2 GB for 512x512x1200). Do not run on the login node.
        """
        for attempt in range(3):  # /home/data occasionally returns corrupt reads (zlib "incorrect data check")
            try:
                data, header = nrrd.read(str(self.ct_path(phase)))
                break
            except zlib.error as e:
                print(f"read error {self.ct_path(phase).name} (attempt {attempt + 1}/3): {e}", flush=True)
                if attempt == 2:
                    raise
        assert header["space"] == "left-posterior-superior", header["space"]
        directions = np.asarray(header["space directions"], dtype=float)
        if not np.allclose(directions, np.diag(np.diag(directions))):
            raise NotImplementedError("non axis-aligned CT direction matrix")
        np.clip(data, *HU_CLIP, out=data)
        data = data.astype(np.int16)
        return CTVolume(
            data=data,
            spacing=np.diag(directions).copy(),
            origin=np.asarray(header["space origin"], dtype=float),
            name=self._series(phase)["name"],
        )

    def load_body_mesh(self, phase: Phase) -> trimesh.Trimesh:
        """Body surface mesh that ships with the dataset (LPS mm, same space as the CT)."""
        return trimesh.load(str(self.mesh_path(phase)), process=False, force="mesh")

    # ---- h5 (video / tracking) -----------------------------------------

    def h5_meta(self) -> dict:
        """Scalar attributes and small datasets; skips the per-frame pose arrays."""
        out = {}
        with h5py.File(self.h5_path, "r") as f:
            for k, v in f.attrs.items():
                if isinstance(v, (str, bytes)) and k in {"clips", "ct", "recordings", "keep_segments"}:
                    v = json.loads(v)
                out[k] = v
            out["n_frames"] = f["status"].shape[0]
            out["n_tracked"] = int(np.count_nonzero(f["status"][:]))
        return out

    @property
    def T_pig_CT(self) -> np.ndarray:
        """Registration of the POST-insufflation CT to the pig (patient-tracker) frame, metres."""
        return np.asarray(self.ct_manifest["registration"]["T_pig_CT"], dtype=float)


# Into the pig frame: X mirror (LPS -> left-handed Unity) and mm -> m. See README "CT".
LPS_MM_TO_PIG_SCALE = np.diag([-0.001, 0.001, 0.001, 1.0])


def post_ct_lps_to_pig(case: Case, p_lps_mm: np.ndarray) -> np.ndarray:
    """Points (N,3) of the post-insufflation CT (LPS mm) -> pig frame (metres, left-handed)."""
    p = np.c_[p_lps_mm, np.ones(len(p_lps_mm))]
    return (np.linalg.inv(case.T_pig_CT) @ LPS_MM_TO_PIG_SCALE @ p.T).T[:, :3]
