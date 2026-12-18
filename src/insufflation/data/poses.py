"""The four poses of the tracking setup, and how they move points between camera and CT.

Each arrow is one pose:

                 tracking camera
   tracked,     /               \\     tracked,
   every frame v                 v    every frame
     laparoscope array       patient array
            | hand-eye             | registration
            v once                 v once
     laparoscope camera            CT

A point seen by the camera reaches the CT in four moves (FramePoses.camera_to_ct):

    camera -> laparoscope array -> tracking camera -> patient array -> CT

All poses are in mm with right-handed axes, like the CT. The camera frame is OpenCV's:
x right, y down, z forward along the optical axis.

Naming: ``a_to_b.apply(p)`` moves points from frame a into frame b (see geometry/transforms.py).
"""
from dataclasses import dataclass

import numpy as np

from insufflation.geometry.transforms import Pose


@dataclass
class FramePoses:
    """The four poses of the diagram at one moment."""
    cam_to_lap_array: Pose          # hand-eye calibration, once
    lap_array_to_tracker: Pose      # tracked, every frame
    patient_array_to_tracker: Pose  # tracked, every frame
    patient_array_to_ct: Pose       # registration, once

    def camera_to_ct(self, points):
        """Move points from the camera frame into the CT, one arrow of the diagram at a time."""
        points = self.cam_to_lap_array.apply(points)         # camera -> laparoscope array
        points = self.lap_array_to_tracker.apply(points)     # laparoscope array -> tracking camera
        points = self.patient_array_to_tracker.undo(points)  # tracking camera -> patient array (backwards)
        points = self.patient_array_to_ct.apply(points)      # patient array -> CT
        return points

    def ct_to_camera(self, points):
        """The same four moves backwards, in reverse order."""
        points = self.patient_array_to_ct.undo(points)
        points = self.patient_array_to_tracker.apply(points)
        points = self.lap_array_to_tracker.undo(points)
        points = self.cam_to_lap_array.undo(points)
        return points

    def camera_to_ct_pose(self):
        """The four moves as one pose. Its inverse is what vision models call the extrinsics
        (world-to-camera, here CT-to-camera, in mm)."""
        return (self.cam_to_lap_array
                .then(self.lap_array_to_tracker)
                .then(self.patient_array_to_tracker.inverse())
                .then(self.patient_array_to_ct))

    def camera_position_in_ct(self):
        return self.camera_to_ct([0, 0, 0])  # the camera sits at the origin of its own frame



# --- Loading the poses from the dataset (<case>.h5) ---------------------------------------------

def load_hand_eye(h5):
    """Hand-eye calibration: where the camera sits relative to the laparoscope's marker array.

    The calibration file moves points from the marker array into the camera ("tracker to cam"),
    and a later correction is applied after it. Both are in mm. We need the opposite direction.
    """
    calibration = Pose.from_matrix(h5.attrs["t_tracker_to_cam"])
    correction = Pose.from_matrix(h5.attrs["t_hand_eye_correction"])
    return calibration.then(correction).inverse()


def load_registration(h5):
    """Registration: where the patient's marker array sits in the post-insufflation CT.

    The export stores it as T_pig_CT in its own conventions (docs/data.md):
    metres, x mirrored on the CT side, y and z swapped on the pig side. We undo all three.
    """
    matrix = h5.attrs["T_pig_CT"]
    rotation = matrix[:3, :3][:, Y_Z_SWAPPED]  # columns belong to the pig side: swap y and z back
    shift = matrix[:3, 3] * 1000               # metres -> mm
    rotation[0] = -rotation[0]                 # row 0 is the CT's x: mirror it back
    shift[0] = -shift[0]
    return Pose(rotation, shift)


def pose_from_unity(matrix):
    """A tracked pose as the export stores it -> our convention.

    The export uses a Unity viewer's convention: metres, and LEFT-handed axes, which here means y and
    z swapped. Swapping y and z back (in the rows and the columns) makes the axes right-handed again.
    """
    return Pose.from_matrix(matrices_from_unity(matrix))


def matrices_from_unity(matrices):
    """pose_from_unity for a stack of 4x4 matrices (..., 4, 4) at once, as 4x4 matrices in mm."""
    matrices = np.asarray(matrices, dtype=float)
    out = np.zeros_like(matrices)
    out[..., :3, :3] = matrices[..., :3, :3][..., Y_Z_SWAPPED, :][..., :, Y_Z_SWAPPED]
    out[..., :3, 3] = matrices[..., :3, 3][..., Y_Z_SWAPPED] * 1000
    out[..., 3, 3] = 1
    return out


Y_Z_SWAPPED = [0, 2, 1]  # take x, then z, then y
