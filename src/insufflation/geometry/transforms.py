"""A pose: how to move points from one coordinate frame into another.

Every move between frames in this project is rigid (nothing stretches): first ROTATE, then SHIFT.

    point_in_new_frame = rotation.apply(point_in_old_frame) + shift

Going back is the opposite, in the opposite order: shift back, then rotate back.
Names say which way points move: cam_to_lap_array.apply(p) takes p from camera coordinates to
laparoscope-array coordinates. Units: millimetres.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class Pose:
    def __init__(self, rotation_matrix, shift_mm):
        self.rotation = Rotation.from_matrix(rotation_matrix)
        self.shift = np.array(shift_mm, dtype=float)

    @staticmethod
    def from_matrix(matrix):
        """From a 4x4 matrix [[R, shift], [0, 0, 0, 1]], the usual way to store a pose in one array."""
        return Pose(matrix[:3, :3], matrix[:3, 3])

    def as_matrix(self):
        """The 4x4 matrix [[R, shift], [0, 0, 0, 1]]."""
        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation.as_matrix()
        matrix[:3, 3] = self.shift
        return matrix

    def apply(self, points):
        """Move points (3,) or (N, 3) into the new frame: rotate, then shift."""
        return self.rotation.apply(points) + self.shift

    def undo(self, points):
        """Move points back into the old frame: shift back, then rotate back."""
        return self.rotation.inv().apply(np.asarray(points, dtype=float) - self.shift)

    def then(self, other):
        """One pose that does this pose first and `other` second."""
        return Pose((other.rotation * self.rotation).as_matrix(), other.apply(self.shift))

    def inverse(self):
        """One pose that goes the opposite way."""
        return Pose(self.rotation.inv().as_matrix(), self.undo([0, 0, 0]))

    def describe(self):
        angle = np.degrees(self.rotation.magnitude())
        length = np.linalg.norm(self.shift)
        return f"rotate {angle:5.1f} deg, then shift {np.round(self.shift, 1)} mm (length {length:.0f} mm)"
