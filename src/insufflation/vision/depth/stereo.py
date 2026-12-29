"""FoundationStereo wrapper: stereo pair -> disparity -> metric depth (human cases).

FoundationStereo (Wen et al., CVPR 2025) takes ONE stereo pair, the left and right image from the same instant,
and returns a dense disparity map: how many pixels each point shifts between the left and the right image. It
uses no video context; every pair is independent. The pair must be rectified and undistorted (both images in one
plane, so a point's match lies on the same row), which `StereoCalibration.rectify` does when the calibration has
the full stereo geometry.

Disparity d becomes depth with the pinhole model of the rectified left camera:

    Z = fx * B / d          fx: focal length in pixels,  B: baseline (distance between the camera centres)

so near points shift a lot and far points little; Z comes out in the unit of B (here mm). That is why stereo
gives metric depth and a single camera does not: B is a known length.

The model code is the `third_party/FoundationStereo` submodule; the weights are not in git (see
`third_party/README.md`). Runs on a GPU only.
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from insufflation.paths import REPO_ROOT, _load_paths_config

FS_REPO = REPO_ROOT / "third_party" / "FoundationStereo"


def default_checkpoint() -> Path:
    """FOUNDATION_STEREO_CKPT, else `foundation_stereo_ckpt` in configs/paths.yaml, else FoundationStereo's own place."""
    env = os.environ.get("FOUNDATION_STEREO_CKPT")
    if env:
        return Path(env).expanduser()
    cfg = _load_paths_config()
    if cfg.get("foundation_stereo_ckpt"):
        return Path(cfg["foundation_stereo_ckpt"]).expanduser()
    return FS_REPO / "pretrained_models" / "23-51-11" / "model_best_bp2.pth"


@dataclass
class StereoCalibration:
    """Calibration of a stereo camera, lengths in mm.

    Either already rectified (`K_left` and `baseline_mm` only), or the full stereo geometry from
    `cv2.stereoCalibrate`: both cameras' K and distortion plus R, T, which move a point from the left camera
    frame into the right one (x_right = R @ x_left + T).
    """
    K_left: np.ndarray
    baseline_mm: float | None = None
    dist_left: np.ndarray | None = None
    K_right: np.ndarray | None = None
    dist_right: np.ndarray | None = None
    R: np.ndarray | None = None
    T_mm: np.ndarray | None = None

    @property
    def needs_rectification(self):
        return self.R is not None

    def rectify(self, left, right):
        """Undistort and rectify a pair -> (left, right, K of the rectified left camera, baseline in mm)."""
        if not self.needs_rectification:
            return left, right, self.K_left, self.baseline_mm
        size = (left.shape[1], left.shape[0])
        R1, R2, P1, P2, *_ = cv2.stereoRectify(self.K_left, self.dist_left, self.K_right, self.dist_right,
                                               size, self.R, self.T_mm, alpha=0)
        out = []
        for img, K, dist, Rr, P in [(left, self.K_left, self.dist_left, R1, P1),
                                    (right, self.K_right, self.dist_right, R2, P2)]:
            mx, my = cv2.initUndistortRectifyMap(K, dist, Rr, P, size, cv2.CV_32FC1)
            out.append(cv2.remap(img, mx, my, cv2.INTER_LINEAR))
        baseline = -P2[0, 3] / P2[0, 0]  # P2 = [K | K @ (-B, 0, 0)]: the right camera sits B to the right
        return out[0], out[1], P1[:3, :3].copy(), float(baseline)


def load_calibration(path) -> StereoCalibration:
    """Read a calibration file.

    - `.txt`, FoundationStereo's own format (rectified pair): line 1 the 9 numbers of K row by row,
      line 2 the baseline in METRES (their convention; converted to mm here).
    - `.yaml`/`.yml`/`.json`: keys `K_left` and `baseline_mm` (rectified), or `K_left`, `dist_left`,
      `K_right`, `dist_right`, `R`, `T_mm` (raw pair, rectified on the fly). Matrices as nested lists.
    """
    path = Path(path)
    if path.suffix == ".txt":
        lines = path.read_text().split("\n")
        K = np.array(lines[0].split(), dtype=np.float64).reshape(3, 3)
        return StereoCalibration(K_left=K, baseline_mm=float(lines[1]) * 1000.0)
    import json
    import yaml
    data = json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in data.items() if isinstance(v, list)}
    return StereoCalibration(K_left=arr["K_left"], baseline_mm=data.get("baseline_mm"),
                             dist_left=arr.get("dist_left"), K_right=arr.get("K_right"),
                             dist_right=arr.get("dist_right"), R=arr.get("R"), T_mm=arr.get("T_mm"))


def disparity_to_depth(disparity, fx, baseline_mm):
    """Disparity (H, W, pixels) -> depth Z (H, W, mm). No depth (nan) where the disparity is not positive or the
    match would lie left of the right image's border (a point the right camera cannot see)."""
    d = np.asarray(disparity, dtype=np.float32)
    columns = np.arange(d.shape[1], dtype=np.float32)[None, :]
    valid = (d > 0) & (columns - d >= 0)
    return np.where(valid, fx * baseline_mm / np.where(valid, d, 1.0), np.nan).astype(np.float32)


class FoundationStereoModel:
    """Loads FoundationStereo once; `disparity(left, right)` per pair.

    valid_iters: refinement steps (FoundationStereo's default 32; 16 is faster, slightly coarser).
    hierarchical: first solve at half size, then refine at full size; recommended above ~1000 px width.
    """

    def __init__(self, checkpoint=None, valid_iters=32, hierarchical=False, device="cuda"):
        import torch
        from omegaconf import OmegaConf
        checkpoint = Path(checkpoint or default_checkpoint())
        if not (FS_REPO / "core" / "foundation_stereo.py").exists():
            raise FileNotFoundError(f"{FS_REPO} is empty: git submodule update --init third_party/FoundationStereo")
        if not checkpoint.exists():
            raise FileNotFoundError(f"no weights at {checkpoint}: see third_party/README.md")
        if str(FS_REPO) not in sys.path:
            sys.path.insert(0, str(FS_REPO))  # their code imports `core.*` and `Utils` from the repo root
        from core.foundation_stereo import FoundationStereo

        cfg = OmegaConf.load(checkpoint.parent / "cfg.yaml")  # architecture settings stored next to the weights
        cfg.setdefault("vit_size", "vitl")
        cfg.valid_iters = valid_iters
        self.args = cfg
        self.model = FoundationStereo(cfg)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)  # official checkpoint, trusted
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()
        self.checkpoint, self.device, self.hierarchical, self.valid_iters = checkpoint, device, hierarchical, valid_iters
        self.torch = torch

    def disparity(self, left, right):
        """Rectified RGB uint8 images (H, W, 3) -> disparity (H, W) in pixels of these images."""
        from core.utils.utils import InputPadder
        torch = self.torch
        to_tensor = lambda img: torch.as_tensor(np.ascontiguousarray(img)).to(self.device).float()[None].permute(0, 3, 1, 2)
        img0, img1 = to_tensor(left), to_tensor(right)
        padder = InputPadder(img0.shape, divis_by=32, force_square=False)  # network needs sizes divisible by 32
        img0, img1 = padder.pad(img0, img1)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
            if self.hierarchical:
                disp = self.model.run_hierachical(img0, img1, iters=self.valid_iters, test_mode=True, small_ratio=0.5)
            else:
                disp = self.model.forward(img0, img1, iters=self.valid_iters, test_mode=True)
        return padder.unpad(disp.float()).cpu().numpy().reshape(left.shape[:2])
