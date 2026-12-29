"""Audit extraction against native CT. This script never modifies the rigid fit."""
import argparse
import json

import numpy as np
from scipy import ndimage

from insufflation.data import Case, REPO_ROOT


def audit(ct, spine, pelvis):
    # Estimate roll from the line joining the two candidate wing centroids.
    centre = np.median(spine[:, :2], axis=0)
    left = pelvis[:, 0] > centre[0]
    if left.all() or not left.any():
        raise ValueError("Unilateral pelvic candidates")
    axis = np.median(pelvis[left, :2], axis=0) - np.median(pelvis[~left, :2], axis=0)
    roll = float(np.degrees(np.arctan2(axis[1], axis[0])))
    axis /= np.linalg.norm(axis)
    lateral = (pelvis[:, :2] - centre) @ axis
    # Compare against a broader search, independent of the original 45 mm window.
    # Per-slab peaks are a continuity check, not anatomical labels.
    stride = np.maximum(1, np.rint(1.5 / ct.spacing).astype(int))
    data = ct.data[tuple(slice(None, None, int(s)) for s in stride)]
    sp = ct.spacing * stride
    step = max(1, round(25 / sp[2]))
    distances = []
    levels = []
    for k in range(0, data.shape[2] - step + 1, step):
        slab = data[:, :, k:k+step]
        z = k * sp[2] + ct.origin[2]
        if z < np.max(pelvis[:, 2]) or z >= np.max(spine[:, 2]):
            continue
        selected = spine[(spine[:, 2] >= z) & (spine[:, 2] < z + step * sp[2])]
        # Use the central tissue component to avoid table hardware and padding.
        lab, n = ndimage.label((slab > -300).mean(2) > .5)
        if not n:
            continue
        body = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
        dorsal = np.arange(body.shape[1])[None, :] >= ndimage.center_of_mass(body)[1]
        density = ((slab >= 350) & (slab <= 1600)).mean(2)
        score = ndimage.gaussian_filter(density * body, 7 / sp[:2]) * dorsal
        peak = np.array(np.unravel_index(score.argmax(), score.shape)) * sp[:2] + ct.origin[:2]
        distance = None
        if len(selected) and score.max() > 0:
            distance = float(np.linalg.norm(peak - np.median(selected[:, :2], axis=0)))
            distances.append(distance)
        levels.append(dict(start_mm=float(z), count=len(selected), peak_offset_mm=distance))
    if not levels or not distances:
        raise ValueError("Insufficient independent axial coverage")
    return dict(wing_angle_deg=roll, left_fraction=float(left.mean()),
                min_lateral_distance_mm=float(np.min(np.abs(lateral))),
                caudal=bool(np.median(pelvis[:, 2]) < np.percentile(spine[:, 2], 35)),
                supported_fraction=float(np.sum(np.array(distances) < 20) / len(levels)),
                slabs=levels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    case = Case(parser.parse_args().case)
    folder = REPO_ROOT / "outputs/track_b/registration" / case.case_id
    with np.load(folder / "selection.npz") as points:
        result = {ph: audit(case.load_ct(ph), points[ph + "_spine"], points[ph + "_pelvis"])
                  for ph in ("pre", "post")}
    (folder / "anatomy.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
