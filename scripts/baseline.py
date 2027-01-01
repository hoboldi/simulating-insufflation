"""Unchanged pre-CT model baseline only. No simulation files are accessed."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from insufflation.data import REPO_ROOT
from insufflation.evaluation import CANDIDATES, STRUCTURES, SEED, candidate, common_roi, load_target, measure
from insufflation.ground_truth import extract


def limits(root, case, policy):
    planes = []
    for mode in policy["candidates"]:
        _, q, _, _ = candidate(root, case, mode)
        a = q["grid"]["affine"]
        planes.append(a[2][3] + q["compartment"]["caudal_work_k"] * q["stride"][2] * a[2][2])
    return max(planes)


def handover_root():
    path = REPO_ROOT / ".env"
    env = dict(s.split("=", 1) for s in path.read_text().splitlines() if "=" in s) if path.exists() else {}
    return Path(os.environ.get("TRACK_A_HANDOVER_ROOT") or env["TRACK_A_HANDOVER_ROOT"])


def load_pre(archive, reg):
    with np.load(archive) as data:
        lab, spacing, origin = data["labels"], data["spacing"], data["origin"]
    grid = reg["grids"]["pre"]
    affine = np.array(grid["affine"])
    stride = np.rint(spacing/np.diag(affine)[:3]).astype(int)
    if (np.any(stride <= 0) or not np.allclose(origin, affine[:3, 3])
            or not np.allclose(spacing, stride*np.diag(affine)[:3])
            or not np.array_equal(lab.shape, np.ceil(grid["shape"]/stride))):
        raise ValueError("Wrong baseline grid")
    k0 = int(np.flatnonzero((lab == 3).any((0, 1)))[0])
    k1 = int(np.flatnonzero((lab == 4).any((0, 1)))[-1])
    return lab, spacing, origin, origin[2] + np.array([k0, k1])*spacing[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--candidate", choices=("primary", *CANDIDATES), default="primary")
    parser.add_argument("--alignment", choices=["rigid", "identity"], default="rigid")
    args = parser.parse_args()
    root = REPO_ROOT / "outputs/track_b"
    folder, q, reg, policy = candidate(root, args.case, args.candidate)
    pelvic_z = limits(root, args.case, policy)
    archive = handover_root() / ("bano" + args.case[-2:]) / "final_masks/pre_labels.npz"
    lab, spacing, origin, pre_range = load_pre(archive, reg)
    block = lab == 3
    summary = dict(protocol="v1", case=args.case, candidate=q["mode"], source=q["source"],
                   selection=policy, approved=False, alignment=args.alignment, seed=SEED, units="mm",
                   pre_range_mm=pre_range.tolist(), pelvic_post_mm=float(pelvic_z),
                   pre_source="Track A pre_labels, block boundary reused for both internal structures",
                   pre_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   target_sha256=hashlib.sha256((folder/"candidate_surfaces.npz").read_bytes()).hexdigest(),
                   metrics={})
    out = root / "baseline" / args.case / q["mode"] / args.alignment
    arrays = {}
    for name in STRUCTURES:
        internal = name != "skin"
        if name != "abdominal_viscera":
            v, f, cut, _ = extract(block if internal else lab > 0, spacing, origin, np.eye(4))
            if internal:
                cut |= v[:, 2] <= pre_range[0]+.5*spacing[2]+1e-6
        roi = common_roi(v, reg, pre_range, pelvic_z, internal)
        target = load_target(folder, name, q["T_post_to_pre"], args.alignment)
        stats, errors, valid = measure(v, f, cut, roi, target, int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
        summary["metrics"][name] = stats
        arrays.update({name+"_v":v, name+"_f":f, name+"_errors_mm":errors, name+"_valid":valid})
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/"baseline_maps.npz", **arrays)
    (out/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
