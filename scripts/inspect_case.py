"""Step 0: print a text summary of one case (no images, no data written to the repo).

Run on a compute node, not the login node (loads two full CTs, ~4 GB peak):
    srun --mem=16G --cpus-per-task=4 .venv/bin/python scripts/inspect_case.py 211116_animal_trial_10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import rough_regions  # noqa: E402
from insufflation.data import PADDING_HU, Case  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default="211116_animal_trial_10")
    ap.add_argument("--skip-meshes", action="store_true")
    args = ap.parse_args()

    case = Case(args.case)
    print(f"# Case {case.case_id}\n{case.dir}\n")

    meta = case.h5_meta()
    clips = meta["clips"]
    print("## h5 / video")
    print(f"frames: {meta['n_frames']}  tracked: {meta['n_tracked']} ({meta['n_tracked'] / meta['n_frames']:.1%})")
    print(f"clips: {len(clips)}, total {sum(c['n_frames'] for c in clips) / 50 / 60:.1f} min at 50 fps")
    print(f"intrinsics fx={meta['fx']:.1f} fy={meta['fy']:.1f} cx={meta['cx']:.1f} cy={meta['cy']:.1f}  {meta['width']}x{meta['height']}")
    print(f"sync_offset_ms: {meta['sync_offset_ms']}  registration: {meta['registration_candidate']}\n")

    for phase in ("pre", "post"):
        t = time.time()
        raw_header = case.ct_header(phase)
        ct = case.load_ct(phase)
        d = ct.data
        print(f"## CT {phase}: {ct.name}")
        print(f"shape {d.shape}  spacing {ct.spacing.round(3)} mm  extent {ct.extent_mm.round(0)} mm")
        print(f"origin LPS {ct.origin.round(1)}  (loaded in {time.time() - t:.0f} s, padding value in file: {PADDING_HU})")
        print(f"raw type in file: {raw_header['type']}")
        q = np.percentile(d[::4, ::4, ::4], [1, 25, 50, 75, 99])
        print(f"HU percentiles (1/25/50/75/99, after clipping): {q.round(0)}")
        rr = rough_regions.compute(ct)
        print("rough regions (threshold placeholder, not a segmentation):")
        for k, v in rr.stats.items():
            print(f"  {k}: {v if not isinstance(v, float) else round(v, 2)}")
        if not args.skip_meshes:
            m = case.load_body_mesh(phase)
            print(f"body mesh: {len(m.vertices)} verts, {len(m.faces)} faces, watertight={m.is_watertight}")
            print(f"  bounds LPS mm: min {m.bounds[0].round(0)} max {m.bounds[1].round(0)}")
        print()
        del ct, d


if __name__ == "__main__":
    main()
