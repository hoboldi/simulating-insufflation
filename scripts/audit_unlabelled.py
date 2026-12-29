"""Generate review locations for cases with no manual guides. No edits to candidates."""
import json
import sys
import numpy as np
from scipy import ndimage as ndi

from insufflation.data import REPO_ROOT
from insufflation.refinement import locate


def main():
    case = sys.argv[1]
    root = REPO_ROOT / "outputs/track_b"
    folder = root / "ground_truth" / case
    with np.load(root / "compartment" / case / "work.npz") as w:
        sp, stride, origin, hu, body = (w[k] for k in ("spacing", "stride", "origin", "hu", "body"))
    with np.load(root / "registration" / case / "step5_start/selection.npz") as z:
        ijk = np.rint((z["post_spine"] - origin) / sp).astype(int)
    seeds = np.zeros(hu.shape, bool)
    seeds[tuple(ijk[((ijk >= 0) & (ijk < hu.shape)).all(1)].T)] = True
    dist = ndi.distance_transform_edt(~seeds, sampling=sp)
    bone = (hu >= 300) & (hu < 1800) & (dist <= 4)
    skin_distance = ndi.distance_transform_edt(body, sampling=sp)
    result = {"case":case, "sites":{}, "manual_labels":False}
    blocks = {}
    for mode in ("nninteractive", "fallback"):
        with np.load(folder / mode / "candidate_masks.npz") as z:
            if not np.allclose(z["origin"], origin) or not np.allclose(z["spacing"], sp):
                raise ValueError("Grid mismatch")
            v, c, gas = (z[k] for k in ("abdominal_viscera", "inner_wall", "gas"))
        if (np.any(v & gas) or np.any((gas | v) & ~c) or np.any(c & ~body)):
            raise ValueError("Inconsistent compartment")
        blocks[mode] = v
        border = c & ~ndi.binary_erosion(c)
        k = np.flatnonzero(c.any((0, 1)))
        regions = {"skeletal overlap":v & bone, "thin exterior":border & (skin_distance < 6),
                   "pelvic end":border & (np.arange(c.shape[2]) == k[0]),
                   "cranial end":border & (np.arange(c.shape[2]) >= k[-1]-3)}
        result[mode] = {}
        for key, mask in regions.items():
            row = locate(mask, stride, sp)
            result[mode][key] = row
            if row["peak"]:
                result["sites"][f"{mode} {key}"] = row["peak"]
    changed = blocks["nninteractive"] ^ blocks["fallback"]
    for key, mask in (("Paraspinal disagreement", changed & (dist <= 40)), ("Block disagreement", changed)):
        row = locate(mask, stride, sp)
        if row["peak"]:
            result["sites"][key] = row["peak"]
    (folder / "review_sites.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
