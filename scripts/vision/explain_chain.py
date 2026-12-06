"""Walk one video frame through the tracking setup and print every step.

Light (reads only the h5: no CT, no video), so fine on the login node:
    uv run --no-sync python scripts/vision/explain_chain.py --case <case>_training --frame 39:2873
"""
import argparse

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from insufflation.data.cases import AtlasCase

np.set_printoptions(precision=1, suppress=True)


def main():
    args = parse_args()
    clip, frame = [int(x) for x in args.frame.split(":")]
    case = AtlasCase(args.case)
    poses = case.poses(clip, frame)
    print(f"clip {clip}, frame {frame} (tracking sample from {case.lag_frames} frames earlier)\n")

    print_the_four_poses(poses)
    follow_a_pixel_to_the_ct_and_back(case, poses)
    compare_with_the_export(case)


def print_the_four_poses(poses):
    print("The four poses of the diagram:")
    print(" hand-eye      cam_to_lap_array         ", poses.cam_to_lap_array.describe())
    print(" tracked       lap_array_to_tracker     ", poses.lap_array_to_tracker.describe())
    print(" tracked       patient_array_to_tracker ", poses.patient_array_to_tracker.describe())
    print(" registration  patient_array_to_ct      ", poses.patient_array_to_ct.describe())


def follow_a_pixel_to_the_ct_and_back(case, poses):
    pixel = [960, 540]  # middle of the image
    ray = case.camera.pixel_to_ray([pixel])[0]
    point = 50 * ray  # the point 50 mm along that pixel's ray, in the camera frame
    print(f"\nPixel {pixel} looks along {ray}. Follow the point 50 mm along that ray:")
    print(f"   camera             {point}")
    point = poses.cam_to_lap_array.apply(point)
    print(f"   laparoscope array  {point}")
    point = poses.lap_array_to_tracker.apply(point)
    print(f"   tracking camera    {point}")
    point = poses.patient_array_to_tracker.undo(point)
    print(f"   patient array      {point}")
    point = poses.patient_array_to_ct.apply(point)
    print(f"   CT                 {point}")
    back_in_camera = poses.ct_to_camera(point)
    print(f"And back: CT -> camera {back_in_camera} -> pixel {case.camera.project([back_in_camera])[0]}")


def compare_with_the_export(case):
    """The export also stores a ready-made camera pose per frame: T_cam_pig, the camera in the pig
    (patient array) frame, in its own conventions. Our four moves should put the camera at the
    same place, looking the same way, with the image the same way up."""
    with h5py.File(case.h5_path, "r") as h5:
        T_cam_pig = h5["T_cam_pig"][:].astype(float)
        T_pig_CT = h5.attrs["T_pig_CT"]
    pig_to_ct = Rotation.from_matrix(T_pig_CT[:3, :3])
    mirror_x = np.array([-1, 1, 1])
    worst_position, worst_angle = 0.0, 0.0
    for row in np.flatnonzero(case.tracked)[::100]:
        # Ours: move the camera's origin, and points 1 mm along its z (forward) and y (image down) axes, into the CT.
        poses = case.poses_at_row(row)
        position = poses.camera_position_in_ct()
        forward = poses.camera_to_ct([0, 0, 1]) - position
        down = poses.camera_to_ct([0, 1, 0]) - position
        # Theirs, with the recipe from docs/README.md (docs/data.md): apply T_pig_CT, then mirror x and metres -> mm.
        # In T_cam_pig, the last column is the camera position, column 2 its forward axis, column 1 its UP axis.
        their_position = (pig_to_ct.apply(T_cam_pig[row, :3, 3]) + T_pig_CT[:3, 3]) * 1000 * mirror_x
        their_forward = pig_to_ct.apply(T_cam_pig[row, :3, 2]) * mirror_x
        their_down = -pig_to_ct.apply(T_cam_pig[row, :3, 1]) * mirror_x
        worst_position = max(worst_position, np.linalg.norm(position - their_position))
        worst_angle = max(worst_angle, angle_deg(forward, their_forward), angle_deg(down, their_down))
    print(f"\nCompared with the export's own camera pose on {len(np.flatnonzero(case.tracked)[::100])} frames: "
          f"worst position difference {worst_position:.4f} mm, worst axis direction difference {worst_angle:.4f} deg")


def angle_deg(a, b):
    """Angle between two directions, in degrees."""
    cos_angle = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="the <case>_training folder")
    parser.add_argument("--frame", default="39:2873", help="clip:frame")
    return parser.parse_args()


if __name__ == "__main__":
    main()
