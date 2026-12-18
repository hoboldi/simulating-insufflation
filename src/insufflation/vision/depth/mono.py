"""Depth Anything 3 (DA3) on laparoscope frames: frames -> depth maps in mm.

DA3 is a multi-view model: given a few frames of one scene, it predicts a depth map per frame and
the camera pose of each frame. It can also be *told* the camera poses and intrinsics ("pose
conditioning"). We know both for the porcine cases, from the tracking (data/poses.py), so:

    frames (undistorted)  +  K  +  tracked camera -> CT poses (mm)
        -> DA3 -> depth per frame, in DA3's own unit
        -> one similarity (Umeyama) between DA3's poses and the tracked ones: its scale turns
           DA3's unit into mm

The scale is only as good as the camera motion within the window: if the camera barely moves,
DA3's and the tracking's paths are both a few mm long and their ratio is mostly noise. The result
says how far the camera moved (``baseline_mm``) and how well the two paths agree after alignment
(``path_error_mm``).

DA3 assumes a pinhole camera, so frames are undistorted first (geometry/camera.py). The depth maps
returned live on that undistorted image: use ``DepthFrames.camera`` (same K, no distortion) with
them, not the case's camera.
"""
from dataclasses import dataclass

import cv2
import numpy as np

RANSAC_FROM = 10  # DA3 aligns with RANSAC from this many frames on (api.py: ransac_view_thresh)


@dataclass
class DepthFrames:
    """DA3's output for one window of frames. Arrays have one entry per frame, full image size."""
    depth_mm: np.ndarray      # (N, H, W) distance along the optical axis (z); NaN outside the image circle
    confidence: np.ndarray    # (N, H, W) DA3's confidence, higher is better (relative within a run)
    images: np.ndarray        # (N, H, W, 3) the undistorted frames that went in
    camera: object            # pinhole Camera of the undistorted frames (geometry/camera.py)
    scale: float              # DA3 unit per mm (from the tracked camera path)
    baseline_mm: float        # how far the tracked camera moved within the window
    path_error_mm: np.ndarray  # (N,) tracked camera position vs DA3's after alignment
    da3_cam_to_ct: np.ndarray  # (N, 4, 4) DA3's own camera poses, aligned to the CT


class DepthAnything3:
    """A loaded DA3 model. Load once, then call ``predict`` per window of frames.

    checkpoint: a Hugging Face name (depth-anything/DA3NESTED-GIANT-LARGE-1.1, ...) or a local folder.
    process_res: DA3 resizes the longer image side to this (multiple of 14) before it runs.
    """

    def __init__(self, checkpoint, device=None, process_res=504):
        import torch
        from depth_anything_3.api import DepthAnything3 as DA3

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu" and device is None:
            print("WARNING: no usable GPU, DA3 runs on the CPU (minutes per chunk instead of seconds)", flush=True)
        self.model = DA3.from_pretrained(checkpoint).to(self.device).eval()
        self.checkpoint = checkpoint
        self.process_res = process_res

    def predict(self, frames, camera, cam_to_ct):
        """frames: (N, H, W, 3) RGB as recorded (with lens distortion); camera: the case's Camera;
        cam_to_ct: (N, 4, 4) tracked camera -> CT poses in mm (AtlasCase.camera_to_ct_matrices)."""
        pinhole = camera.pinhole()
        images = np.stack([camera.undistort(frame) for frame in frames])
        intrinsics = np.repeat(pinhole.K[None].astype(np.float32), len(images), axis=0)
        extrinsics = np.linalg.inv(cam_to_ct).astype(np.float32)  # CT -> camera, OpenCV, mm

        prediction, raw_extrinsics = self._run_keeping_raw_poses(images, extrinsics, intrinsics)
        scale, path_error, da3_cam_to_ct = compare_paths(
            raw_extrinsics, extrinsics, ransac_from=RANSAC_FROM if self.used_ransac else 10**9)
        baseline = float(np.linalg.norm(np.ptp(cam_to_ct[:, :3, 3], axis=0)))

        height, width = images.shape[1:3]
        outside = pinhole.mask == 0
        depth_mm = to_full_size(prediction.depth, width, height)  # DA3 already divided by the scale: mm
        depth_mm[:, outside] = np.nan
        confidence = to_full_size(prediction.conf, width, height) if prediction.conf is not None \
            else np.ones_like(depth_mm)
        return DepthFrames(depth_mm=depth_mm, confidence=confidence, images=images, camera=pinhole,
                           scale=float(scale), baseline_mm=baseline,
                           path_error_mm=path_error, da3_cam_to_ct=da3_cam_to_ct)

    def _run_keeping_raw_poses(self, images, extrinsics, intrinsics):
        """Pose-conditioned DA3, plus the poses DA3 itself predicted.

        DA3 aligns its prediction to the given poses at the end of ``inference`` (Umeyama: depth is
        divided by the scale, its poses are replaced by ours). We keep a copy of its own poses from
        just before that step, to see how well they agree with the tracking.

        From 10 frames on, DA3 fits with RANSAC. At 50 fps, neighbouring frames can share nearly the
        same tracked pose and a RANSAC sample is then degenerate (evo's GeometryException): the chunk
        is retried with the plain fit over all frames (``self.used_ransac`` says which was used).
        """
        from evo.core.geometry import GeometryException

        try:
            self.used_ransac = len(images) >= RANSAC_FROM
            return self._run_aligned(images, extrinsics, intrinsics, RANSAC_FROM)
        except GeometryException:
            self.used_ransac = False
            return self._run_aligned(images, extrinsics, intrinsics, ransac_from=10**9)

    def _run_aligned(self, images, extrinsics, intrinsics, ransac_from):
        model = self.model
        align = model._align_to_input_extrinsics_intrinsics
        raw = {}

        def keep_then_align(ext, ixt, prediction, *args, **kwargs):
            raw["extrinsics"] = np.array(prediction.extrinsics, copy=True)
            kwargs["ransac_view_thresh"] = ransac_from
            return align(ext, ixt, prediction, *args, **kwargs)

        model._align_to_input_extrinsics_intrinsics = keep_then_align
        try:
            prediction = model.inference(list(images), extrinsics=extrinsics, intrinsics=intrinsics,
                                         align_to_input_ext_scale=True, process_res=self.process_res)
        finally:
            del model._align_to_input_extrinsics_intrinsics  # back to the class method
        return prediction, raw["extrinsics"]


def compare_paths(da3_extrinsics, tracked_extrinsics, ransac_from=10):
    """The similarity that maps the tracked camera path onto DA3's, the way DA3 computes it.

    Returns its scale (DA3 unit per mm), how far each tracked camera is from DA3's after alignment
    (N,) in mm, and DA3's own cameras moved into the CT (N, 4, 4) camera -> CT.
    """
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    tracked = as_4x4(tracked_extrinsics)
    da3 = as_4x4(da3_extrinsics)
    # Same call as DepthAnything3._align_to_input_extrinsics_intrinsics, so the same scale.
    # The similarity maps CT points into DA3's frame: p_da3 = scale * R @ p_ct + t
    R, t, scale = align_poses_umeyama(da3, tracked, ransac=len(tracked) >= ransac_from, random_state=42)
    da3_poses = np.linalg.inv(da3)  # DA3's camera -> DA3 world
    tracked_centres_in_da3 = scale * (np.linalg.inv(tracked)[:, :3, 3] @ R.T) + t
    path_error_mm = np.linalg.norm(da3_poses[:, :3, 3] - tracked_centres_in_da3, axis=1) / scale

    # DA3's cameras in the CT: undo the similarity, p_ct = R.T @ (p_da3 - t) / scale
    da3_cam_to_ct = np.repeat(np.eye(4)[None], len(da3), axis=0)
    da3_cam_to_ct[:, :3, :3] = R.T @ da3_poses[:, :3, :3]
    da3_cam_to_ct[:, :3, 3] = (da3_poses[:, :3, 3] - t) @ R / scale
    return float(scale), path_error_mm, da3_cam_to_ct


def as_4x4(extrinsics):
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    if extrinsics.shape[-2] == 4:
        return extrinsics
    out = np.repeat(np.eye(4)[None], len(extrinsics), axis=0)
    out[:, :3] = extrinsics
    return out


def to_full_size(maps, width, height):
    """DA3 works on a resized image (longer side = process_res, no cropping): resize back."""
    return np.stack([cv2.resize(np.asarray(m, dtype=np.float32), (width, height),
                                interpolation=cv2.INTER_LINEAR) for m in maps])
