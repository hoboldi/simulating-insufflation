"""Generate new candidate surfaces from an explicit source. No simulation input."""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

from insufflation.compartment import assemble, largest
from insufflation.data import REPO_ROOT
from scripts.prepare_ground_truth import export_masks


def main():
    mode, case = sys.argv[1:]
    root = REPO_ROOT / "outputs/track_b"
    run = root / "compartment" / case
    info = json.loads((run / "inputs.json").read_text())
    reg = json.loads((root / "registration" / case / "step5_start/registration.json").read_text())
    if reg["case"] != case or info["case"] != case or reg["grids"]["post"] != info["grid"]:
        raise ValueError("Wrong registration grid")
    with np.load(run / "work.npz") as w:
        ref, hu, body, stride, spacing = (w[k] for k in ("reference", "hu", "body", "stride", "spacing"))
    if mode == "fallback":
        block = ref
        source = "Track A frozen abdo fallback + Track B CT compartment reconstruction"
    elif mode == "nninteractive":
        votes = np.load(run / "predictions.npz")["votes"]
        if votes.shape != (3, *ref.shape) or votes.dtype != bool:
            raise ValueError("Expected three registered work-grid votes")
        block = largest(sum((ndi.binary_fill_holes(m).astype(np.int8) for m in votes)) >= 2)
        source = "Track B nnInteractive v2.0 with prompts derived from Track A frozen abdo"
        info["prompts"] = json.loads((run / "prompts.json").read_text())
        info["vote_volume_ml"] = (votes.sum(axis=(1, 2, 3)) * spacing.prod() / 1000).tolist()
        info["partial_vote_voxels"] = int((votes.any(0) & ~votes.all(0)).sum())
    else:
        raise ValueError(mode)
    # The first occupied plane is a surrogate from a previously cropped annotation.
    k = int(np.flatnonzero(ref.any((0, 1)))[0])
    support = np.arange(ref.shape[2])[None, None, :] >= k
    masks, checks = assemble(hu, body, block, spacing, support)
    checks["caudal_work_k"] = k
    checks["pelvic_limit"] = "approximate axial support from frozen abdo, review required"
    visc = masks["abdominal_viscera"]
    checks["reference_coverage"] = float((visc & ref).sum() / ref.sum())
    checks["outside_reference_fraction"] = float((visc & ~ref).sum() / visc.sum())
    report = dict(case=case, grid=info["grid"], stride=stride.tolist(), T_post_to_pre=reg["T_post_to_pre"],
                  mask_frame="native post LPS mm", surface_frame="pre LPS mm", preview_frame="post LPS mm",
                  registration="step5_start, provisional", approved=False, source=source, mode=mode,
                  inputs=info, compartment=checks, status={}, qc={})
    out = root / "ground_truth" / case / mode
    out.mkdir(parents=True, exist_ok=True)
    export_masks(out, masks, report)
    # Preserve separate caps at the annotation cutoff, away from the actual CT edges.
    cuts = {}
    t = np.linalg.inv(reg["T_post_to_pre"])
    with np.load(out / "candidate_surfaces.npz") as s:
        for name in ("inner_wall", "abdominal_viscera"):
            z = s[name + "_v"] @ t[2, :3] + t[2, 3]
            cuts[name + "_pelvic_v"] = z <= info["grid"]["affine"][2][3] + (k + .5) * spacing[2] + 1e-6
    np.savez(out / "pelvic_vertices.npz", **cuts)


if __name__ == "__main__":
    main()
