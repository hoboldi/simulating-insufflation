"""One ATLAS porcine case: video frames, tracking and CT.

Reads the case folder (``<case>_training``): the ``.h5`` with camera, tracking and calibration, the
clips, and the post-insufflation CT with its body mesh. The poses themselves are in ``poses.py``.
Data description: docs/data.md.
"""
import json
from pathlib import Path

import h5py
import numpy as np

from insufflation.data.poses import FramePoses, load_hand_eye, load_registration, pose_from_unity
from insufflation.geometry.camera import Camera


class AtlasCase:
    """Everything in one case folder (<case>_training)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.h5_path = next(self.folder.glob("*.h5"))
        with h5py.File(self.h5_path, "r") as h5:
            self.camera = load_camera(h5)
            # one row per video frame: which clip and frame it is, and whether it was tracked
            self.clip_id = h5["clip_id"][:]
            self.frame_in_clip = h5["frame_in_clip"][:]
            self.tracked = h5["status"][:] == 1
            # tracked poses, one 4x4 matrix per row, as the export stores them (see pose_from_unity)
            self.lap_array_matrices = h5["T_tracker_world"][:]
            self.patient_array_matrices = h5["T_phantom_world"][:]
            # the two poses that never change
            self.cam_to_lap_array = load_hand_eye(h5)
            self.patient_array_to_ct = load_registration(h5)
            # the tracking runs ~200 ms ahead of the video: about 10 frames at 50 fps
            fps = json.loads(h5.attrs["clips"])[0]["fps"]
            self.lag_frames = round(h5.attrs["sync_offset_ms"] / 1000 * fps)
            ct_name = json.loads(h5.attrs["ct"])["post_insufflation"]
        self.ct_path = self.folder / "ct" / f"{ct_name}.nrrd"
        self.body_mesh_path = self.folder / "ct" / f"{ct_name}.obj"

    def poses(self, clip, frame):
        """The four poses for one video frame, or None if it was not tracked.

        The tracking sample that belongs to video frame i was recorded lag_frames earlier
        (docs/data.md).
        """
        row = self.find_row(clip, frame - self.lag_frames)
        return None if row is None else self.poses_at_row(row)

    def poses_at_row(self, row):
        if not self.tracked[row]:
            return None
        return FramePoses(cam_to_lap_array=self.cam_to_lap_array,
                          lap_array_to_tracker=pose_from_unity(self.lap_array_matrices[row]),
                          patient_array_to_tracker=pose_from_unity(self.patient_array_matrices[row]),
                          patient_array_to_ct=self.patient_array_to_ct)

    def camera_positions_in_ct(self, every=10):
        """Camera position in the CT (N, 3) for every n-th tracked frame."""
        rows = np.flatnonzero(self.tracked)[::every]
        return np.array([self.poses_at_row(row).camera_position_in_ct() for row in rows])

    def find_row(self, clip, frame):
        rows = np.flatnonzero((self.clip_id == clip) & (self.frame_in_clip == frame))
        return rows[0] if len(rows) > 0 else None

    def clip_path(self, clip):
        return self.folder / "clips" / f"lap_{clip:04d}.mp4"


def load_camera(h5):
    a = h5.attrs
    K = np.array([[a["fx"], 0, a["cx"]],
                  [0, a["fy"], a["cy"]],
                  [0, 0, 1]])
    return Camera(K=K, dist=a["dist_coeffs"], mask=h5["mask"][:])
