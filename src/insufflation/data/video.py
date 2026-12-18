"""Read laparoscope video frames (monocular porcine, stereo human)."""
import cv2
import numpy as np


def read_frame(path, index):
    """One video frame as RGB (height, width, 3)."""
    return read_frames(path, [index])[0]


def read_frames(path, indices):
    """Several frames of one video as RGB (N, height, width, 3), in the order asked for.

    Seeks once to the first frame and then reads forward, which is much faster than seeking to
    each frame in a compressed video.
    """
    indices = [int(i) for i in indices]
    wanted = set(indices)
    video = cv2.VideoCapture(str(path))
    video.set(cv2.CAP_PROP_POS_FRAMES, min(indices))
    frames = {}
    for index in range(min(indices), max(indices) + 1):
        ok, bgr = video.read()
        if not ok:
            video.release()
            raise RuntimeError(f"cannot read frame {index} of {path}")
        if index in wanted:
            frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    video.release()
    return np.stack([frames[i] for i in indices])
