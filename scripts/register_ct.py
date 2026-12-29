"""Run under Slurm from repository root with python -m scripts.register_ct."""
import argparse
import json
import os

import numpy as np

from insufflation.data import Case, REPO_ROOT
from insufflation.registration import icp, residuals, skeletal_regions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    case = Case(args.case)
    out = REPO_ROOT / "outputs/track_b/registration" / case.case_id
    out.mkdir(parents=True, exist_ok=True)
    regions, grids = {}, {}
    for phase in ("pre", "post"):
        print("Reading", phase, flush=True)
        ct = case.load_ct(phase)
        grids[phase] = dict(shape=list(ct.data.shape), affine=ct.affine.tolist(), series=ct.name)
        regions[phase] = skeletal_regions(ct)
        del ct
    pre, post = regions["pre"], regions["post"]
    t, fit = icp(post["spine"], pre["spine"], workers)
    qc = residuals(pre, post, t, workers)
    result = dict(case=case.case_id, grids=grids, frame="pre CT LPS mm", T_post_to_pre=t.tolist(),
                  fit=fit, residuals_mm=qc, review="pending human anatomical review")
    # Keep geometry and report paired even if an earlier run exists.
    tmp = out / f".selection-{os.getpid()}.npz"
    np.savez(tmp, **{f"{ph}_{key}": pts for ph, group in regions.items() for key, pts in group.items()},
             T_post_to_pre=t)
    tmp.replace(out / "selection.npz")
    tmp = out / f".registration-{os.getpid()}.json"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "registration.json")
    print("Registration saved. Human review required.", flush=True)


if __name__ == "__main__":
    main()
