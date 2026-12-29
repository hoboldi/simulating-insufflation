"""Prepare native image and annotation-derived prompts for offline Track B inference."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from insufflation.compartment import boxes
from insufflation.data import Case, REPO_ROOT
from insufflation.rough_regions import compute


def main():
    import sys
    case = Case(sys.argv[1])
    root = REPO_ROOT / "outputs/track_b"
    run = root / "compartment" / case.case_id
    run.mkdir(parents=True, exist_ok=True)
    env = dict(s.split("=", 1) for s in (REPO_ROOT / ".env").read_text().splitlines() if "=" in s)
    handover = Path(os.environ.get("TRACK_A_HANDOVER_ROOT") or env["TRACK_A_HANDOVER_ROOT"])
    archive = handover / ("bano" + case.case_id[-2:]) / "final_masks/post_eval.npz"
    ct = case.load_ct("post")
    with np.load(archive, allow_pickle=False) as z:
        stride = np.rint(z["spacing"] / ct.spacing).astype(int)
        reference = z["abdo"].astype(bool)
        if (np.any(stride < 1) or not np.allclose(z["origin"], ct.origin)
                or not np.allclose(z["spacing"], ct.spacing * stride)
                or not np.array_equal(reference.shape, np.ceil(ct.data.shape / stride))):
            raise ValueError("Incompatible reference grid")
    rr = compute(ct, tuple(map(int, stride)))
    body = rr.labels > 0
    bounds = ndi.find_objects(body.astype(np.uint8))[0]
    lo = np.maximum(0, np.array([s.start for s in bounds]) * stride - 8)
    hi = np.minimum(ct.data.shape, np.array([s.stop for s in bounds]) * stride + 8)
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    np.save(run / "post_crop.npy", np.ascontiguousarray(ct.data[region]))
    np.savez_compressed(run / "work.npz", hu=ct.data[tuple(slice(None,None,s) for s in stride)],
                        body=body, reference=reference, stride=stride, offset=lo, spacing=rr.spacing,
                        origin=ct.origin, shape=ct.data.shape)
    info = dict(case=case.case_id, grid=dict(series=ct.name, affine=ct.affine.tolist(), shape=list(ct.data.shape)),
                reference="Track A final_masks/post_eval.npz: abdo only",
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                boxes=boxes(reference, stride, ct.data.shape))
    (run / "inputs.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
