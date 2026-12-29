"""Sample the Phase 0 corrected post labels on the exact candidate grid."""
import sys

import numpy as np

from insufflation import segmentation
from insufflation.data import Case, REPO_ROOT


def main():
    case = Case(sys.argv[1])
    root = REPO_ROOT / "outputs/track_b"
    run = root / "compartment" / case.case_id
    target = run / "refined"
    target.mkdir(exist_ok=True)
    ct = case.load_ct("post")
    folder = segmentation.find_exports(case)["post"]
    seg = segmentation.load(folder, ct, segmentation.FIXES.get((case.case_id, "post")))
    with np.load(run / "work.npz") as w:
        stride, sp = w["stride"], w["spacing"]
        if not (np.allclose(w["origin"], ct.origin) and np.allclose(sp, ct.spacing * stride)
                and np.array_equal(w["shape"], ct.data.shape)):
            raise ValueError("Grid mismatch")
        sample = tuple(slice(None, None, int(x)) for x in stride)
        shape = ct.data[sample].shape
    masks = {str(i): np.zeros(shape, bool) for i in range(23, 31)}
    protect = np.zeros(shape, bool)
    for layer in seg.layers:
        x = layer[sample]
        for key in masks:
            masks[key] |= x == int(key)
        protect |= (x != 0) & (x != 23) & (x != 24)
    with np.load(root / "registration" / case.case_id / "step5_start/selection.npz") as z:
        ijk = np.rint(ct.lps_to_index(z["post_spine"]) / stride).astype(int)
    spine = np.zeros(shape, bool)
    spine[tuple(ijk[((ijk >= 0) & (ijk < shape)).all(axis=1)].T)] = True
    np.savez_compressed(target / "labels.npz", **masks, protect=protect, spine=spine)


if __name__ == "__main__":
    main()
