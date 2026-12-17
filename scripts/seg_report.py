"""Check the manual organ segmentation of one case and write a markdown report to outputs/.

Usage (compute node): python scripts/seg_report.py 210914_animal_trial_03
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import segmentation  # noqa: E402
from insufflation.data import Case  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
case = Case(args[0] if args else "210914_animal_trial_03")
t = time.time()
cts = {ph: case.load_ct(ph) for ph in ("pre", "post")}
print(f"CTs loaded {time.time() - t:.0f} s", flush=True)
res = segmentation.run_case(case, cts, check_copy="--no-copy-check" not in sys.argv)
print(f"analysis done {time.time() - t:.0f} s", flush=True)
for ph, c in res["checks"].items():
    print(ph, c, flush=True)
out = Path("outputs") / f"seg_report_{case.case_id}.md"
out.write_text(res["markdown"])
print(res["markdown"])
