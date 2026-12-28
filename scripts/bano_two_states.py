"""Two states per run, for the hand-over to track B (conda env `sofa`, reads saved runs only, about 20 s per case).

    BANO_CONFIG=configs/bano_case10.yaml python scripts/bano_two_states.py [--runs nw_tied sc_contact ...]
    -> <out_dir>/eval_final/states.md and states.json (nothing else is written)

strict pass = the unchanged rule of bano_report.py: 12 mmHg reached, no inverted tets in any step of the final hold, at rest
              and, with contact, no viscera node more than 1 mm inside the wall.
usable      = 12 mmHg reached, at rest, no inverted tets in any step of the final hold and, with contact, at most 5 viscera
              nodes inside the wall (counted at ANY depth), none deeper than 3 mm.
"usable" existed before only for the gravity step. It was extended to the main runs AFTER their results were known
(Adrian, 2026-12-28). It does not replace the strict rule: a run that is only usable stays FAILED in the strict sense.
A bonded run has no contact: its viscera nodes cannot slide, so neither rule checks penetration there (as before).
A gravity step has no 12 mmHg: there only the last state and the penetration are checked.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from insufflation.bano import load_config, out_dir, save_json  # noqa: E402
from insufflation.contact_mesh import body_of, points_in_tets  # noqa: E402
from insufflation.sim.sofa_scene import penetration_depth, tet_volumes  # noqa: E402
from bano_gate import hold_inversions  # noqa: E402

MAX_NODES, MAX_DEPTH_MM, STRICT_MM, REST_MM = 5, 3.0, 1.0, 0.1
RUNS = ("sc_gravity", "nw_tied", "sc_contact", "sc_contact_A")


def nodes_in_wall(od, mesh_name, x):
    """Depth (mm) of every viscera node that lies inside a wall tet, same test as bano_report.geometry."""
    m = np.load(od / "mesh" / f"{mesh_name}.npz")
    fa, fw = m["crack_free_abdo"], m["crack_free_wall"]
    q = np.setdiff1d(np.unique(fa), np.intersect1d(fa.ravel(), fw.ravel()))
    q = q[points_in_tets(x, m["tets"][body_of(m["tet_label"]) == 0], x[q])]
    return np.abs(penetration_depth(x, np.vstack([fw, m["crack_attached_wall"]]), x[q])) if len(q) else np.zeros(0)


def state(od, name):
    d = od / "sim" / name
    if not (d / "result.npz").is_file():
        return {"name": name, "strict": None, "usable": None, "why_not_strict": ["no result"], "why_not_usable": ["no result"]}
    ck, r = json.loads((d / "checks.json").read_text()), np.load(d / "result.npz")
    gravity = ck["steps"] == "gravity"
    c = ck["runs"]["gravity_fixed_point"][-1]["checks"] if gravity else ck["runs"]["insufflation"]["checks"]
    m = np.load(od / "mesh" / f"{ck['mesh']}.npz")
    inv = int((np.sign(tet_volumes(r["final"], m["tets"])) != np.sign(tet_volumes(r["rest"], m["tets"]))).sum())
    common = [] if c["status"] == "ok" else [f"stopped: {c['status']}"]
    if gravity:
        if any(f.startswith("not at rest") for f in c["flags"]):
            common.append("not at rest")
    else:
        h, mo = hold_inversions(d), c.get("motion_mm")
        if not h or not h["steps"]:
            common.append("full pressure not reached")
        elif h["bad"]:
            common.append(f"inverted tets in {h['bad']} of {h['steps']} steps of the final hold")
        if not mo or mo["p99"] >= REST_MM:
            common.append("not at rest")
        if ck["pressure_mmhg"] != 12.0:
            common.append(f"pressure {ck['pressure_mmhg']} mmHg")
    if inv:
        common.append(f"{inv} inverted tets in the final state")
    # other sanity checks of the simulation (wall volume, displacement, NaN) count for both states, as in bano_report.py
    common += [f for f in c["flags"] if "volume change" in f or "displacement" in f or "NaN" in f]
    out = {"name": name, "contact": bool(ck["contact"]), "gravity_step": gravity}
    strict, usable = list(common), list(common)
    if ck["contact"]:
        dep = nodes_in_wall(od, ck["mesh"], r["final"])
        n1, mx = int((dep > STRICT_MM).sum()), float(dep.max()) if len(dep) else 0.0
        out.update(nodes_in_wall=len(dep), nodes_over_1mm=n1, max_depth_mm=mx)
        if n1:
            strict.append(f"{n1} viscera node(s) more than 1 mm inside the wall (max {mx:.4g} mm)")
        if len(dep) > MAX_NODES:
            usable.append(f"{len(dep)} viscera nodes inside the wall (limit {MAX_NODES})")
        if mx > MAX_DEPTH_MM:
            usable.append(f"deepest node {mx:.1f} mm (limit {MAX_DEPTH_MM} mm)")
    out.update(strict=not strict, usable=not usable, why_not_strict=strict, why_not_usable=usable)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--out", default="states", help="file name without ending, in eval_final")
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    with ProcessPoolExecutor(max_workers=min(4, len(a.runs))) as ex:
        res = list(ex.map(state, [od] * len(a.runs), a.runs))
    yn = {True: "yes", False: "NO", None: "no result"}
    L = [f"# {cfg['case']}: two states per run", "", "| Run | Strict pass | Usable | Viscera nodes inside the wall (any depth / > 1 mm / max mm) | Reason |",
         "|---|---|---|---|---|"]
    for s in res:
        p = f"{s['nodes_in_wall']} / {s['nodes_over_1mm']} / {s['max_depth_mm']:.2f}" if "nodes_in_wall" in s else "not checked (no contact)"
        L.append(f"| `{s['name']}` | {yn[s['strict']]} | {yn[s['usable']]} | {p} | {'; '.join(s['why_not_strict']) or '–'} |")
    L += ["", *__doc__.split("\n\n")[2].splitlines()]
    save_json(od / "eval_final" / f"{a.out}.json", res)
    (od / "eval_final" / f"{a.out}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
