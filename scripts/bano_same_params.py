"""Check that a case config has the same parameters as the case 03 config. Only the case and the paths may differ.

    .venv/bin/python scripts/bano_same_params.py configs/bano_case10.yaml
"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAY_DIFFER = {"case", "out_dir", "regions.prompts_dir"}


def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}{k}.")
        else:
            yield pre + str(k), v


a = dict(flat(yaml.safe_load((ROOT / "configs" / "bano_case03.yaml").read_text())))
b = dict(flat(yaml.safe_load(Path(sys.argv[1]).read_text())))
diff = [k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
bad = [k for k in diff if k not in MAY_DIFFER]
print(f"{len(a)} parameters, different: {diff}")
if bad:
    sys.exit(f"NOT the same parameters as case 03: {bad}")
print("same parameters as case 03")
