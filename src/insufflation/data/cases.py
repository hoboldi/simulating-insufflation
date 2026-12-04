"""Case registry: list the cases of a cohort and find each case's files.

One ``Case`` per procedure, porcine or human. It knows where its pre-/post-insufflation CT,
segmentations, video, poses and calibration are, and which of them exist
(human cases have no post-insufflation CT; porcine video is monocular, human video is stereo).
"""
