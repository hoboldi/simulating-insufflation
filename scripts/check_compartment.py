"""Audit post candidates against Phase 0 labels. No changes to masks or prompts."""
import json
import sys

import numpy as np

from insufflation import segmentation
from insufflation.data import Case, REPO_ROOT


def main():
    case = Case(sys.argv[1])
    root = REPO_ROOT / "outputs/track_b/ground_truth" / case.case_id
    ct = case.load_ct("post")
    folder = segmentation.find_exports(case)["post"]
    if folder is None:
        raise ValueError("No matching post labels")
    seg = segmentation.load(folder, ct, segmentation.FIXES.get((case.case_id, "post")))
    for mode in ("nninteractive", "fallback"):
        d = root / mode
        with np.load(d / "candidate_masks.npz") as data:
            stride = data["stride"]
            step = tuple(slice(None, None, int(x)) for x in stride)
            if not np.allclose(data["spacing"], ct.spacing * stride) or not np.allclose(data["origin"], ct.origin):
                raise ValueError("Grid mismatch")
            masks = {k: data[k] for k in ("inner_wall", "abdominal_viscera", "gas")}
        out = {}
        for label in range(23, 31):
            known = np.zeros(masks["inner_wall"].shape, bool)
            for layer in seg.layers:
                known |= layer[step] == label
            if not known.any():
                continue
            row = {k: float(m[known].mean()) for k, m in masks.items()}
            if label == 24:
                conflict = masks["abdominal_viscera"] & known
                counts = conflict.sum(axis=(0, 1))
                if counts.any():
                    k = int(counts.argmax())
                    ii, jj = np.where(conflict[:, :, k])
                    j = len(ii) // 2
                    row["inspect_native_ijk"] = ([ii[j], jj[j], k] * stride).tolist()
            out[str(label)] = row
        (d / "label_checks.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
