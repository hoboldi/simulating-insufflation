"""The laparoscope camera: pixel <-> viewing ray in the camera frame.

Camera frame (OpenCV): origin at the optical centre, x right, y down, z forward along the optical
axis. A point (X, Y, Z) lands at the pixel

    u = fx * X / Z + cx        v = fy * Y / Z + cy        (K holds fx, fy, cx, cy)

Because of the division by Z, a pixel only fixes a ray, not a point: its depth must come from
somewhere else (here: the CT). The recorded frames are distorted by the wide-angle lens; OpenCV's
5-coefficient distortion model is undone going pixel -> ray and applied going point -> pixel.
"""
from dataclasses import dataclass

import cv2
import numpy as np

UNTIL_CONVERGED = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)


@dataclass
class Camera:
    K: np.ndarray     # intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], in pixels
    dist: np.ndarray  # lens distortion coefficients k1, k2, p1, p2, k3
    mask: np.ndarray  # 255 inside the round endoscope image, 0 outside

    def pixel_to_ray(self, pixels):
        """Pixels (N, 2) -> unit-length viewing directions (N, 3) in the camera frame."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        # undo the lens and K: gives (X/Z, Y/Z) for each pixel
        xy = cv2.undistortPoints(pixels, self.K, self.dist, criteria=UNTIL_CONVERGED).reshape(-1, 2)
        rays = np.hstack([xy, np.ones((len(xy), 1))])  # (X/Z, Y/Z, 1) points along the ray
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def project(self, points):
        """Points in the camera frame (N, 3) -> pixels (N, 2), lens distortion included."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 3)
        no_rotation = no_translation = np.zeros(3)  # points are already in the camera frame
        pixels, _ = cv2.projectPoints(points, no_rotation, no_translation, self.K, self.dist)
        return pixels.reshape(-1, 2)

    def undistort(self, image):
        """Image recorded through the lens -> the image an ideal pinhole camera with the same K sees.

        Depth networks (DA3) assume a pinhole camera, so frames are undistorted before they go in.
        Use with ``pinhole()``: the result is a camera with the same K and no distortion.
        """
        return cv2.undistort(image, self.K, self.dist, None, self.K)

    def pinhole(self):
        """This camera after ``undistort``: same K, no distortion, mask undistorted too."""
        mask = cv2.undistort(self.mask, self.K, self.dist, None, self.K)
        return Camera(K=self.K.copy(), dist=np.zeros(5), mask=np.where(mask > 127, 255, 0).astype(np.uint8))

    def image_circle(self):
        """Centre (u, v) and radius of the round endoscope image, in pixels."""
        v, u = np.nonzero(self.mask)
        return u.mean(), v.mean(), np.sqrt(len(u) / np.pi)
