"""Gate between two jobs of a Slurm chain: exit code 0 only if the step passed its checks, so that `afterok` stops the
chain on a failed step (bano_sim.py itself ends with 0 also after a failed run). Env: sofa or mesh (numpy, scipy).

    python scripts/bano_gate.py mesh contact_coarse_smooth3_iw [--labels-suffix _innerwall]
    python scripts/bano_gate.py gravity iw_gravity
    python scripts/bano_gate.py full iw_contact
    python scripts/bano_gate.py gravtest gt_new0 --track 10516
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, out_dir  # noqa: E402


def gate_mesh(cfg, name, suffix):
    od = out_dir(cfg)
    rep = json.loads((od / "mesh" / f"{name}.json").read_text())
    bad = []
    for k in ("non_positive_tets", "shared_boundary_vertices", "inner_wall_nodes_on_skin"):
        # the tied variant may touch the skin remnants of the crack; there it is only reported
        if rep.get(k) and not (k == "inner_wall_nodes_on_skin" and name.startswith("tied")):
            bad.append(f"{k} = {rep[k]}")
    if (rep.get("crack") or {}).get("weak_surface_nodes_left"):
        bad.append(f"{rep['crack']['weak_surface_nodes_left']} surface nodes with fewer than 3 tets")
    for nm, v in rep["volume_check"].items():
        # the diaphragm is a 5 mm layer: the accepted tied mesh of stage 3 was already 8 % off there
        if abs(v["rel_diff"]) > (0.12 if nm == "diaphragm" else 0.05):
            bad.append(f"volume {nm} off by {100 * v['rel_diff']:.1f} %")
    m = np.load(od / "mesh" / f"{name}.npz")
    if name.startswith("contact"):
        # attachment around the kidneys: one patch per side, at the kidneys, at the back
        from scipy.spatial import cKDTree

        lz = np.load(od / "regions" / f"labels_pre{suffix}.npz")
        kid = np.load(od / "seg" / "pre_kidneys.npz")["work"]
        kp = np.argwhere(kid) * lz["spacing"] + lz["origin"]
        inside = float((lz["labels"][kid] == 3).mean())
        p, f = m["points"], m["crack_attached_wall"]
        a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 200  # cm2
        cen = (a + b + c) / 3
        d = cKDTree(kp).query(cen)[0]
        mid = float(kp[:, 0].min() + kp[:, 0].max()) / 2
        for side, s, ks in (("right", cen[:, 0] < mid, kp[:, 0] < mid), ("left", cen[:, 0] >= mid, kp[:, 0] >= mid)):
            ar = float(area[s].sum())
            txt = f"{side}: {int(s.sum())} faces, {ar:.0f} cm2"
            if s.any():
                lo, hi = cen[s].min(0), cen[s].max(0)
                kl, kh = kp[ks].min(0), kp[ks].max(0)
                txt += " | attached " + " ".join(f"{q}[{u:.0f},{v:.0f}]" for q, u, v in zip("xyz", lo, hi))
                txt += " | kidney " + " ".join(f"{q}[{u:.0f},{v:.0f}]" for q, u, v in zip("xyz", kl, kh))
            print("attachment", txt)
            if ar < 40:
                bad.append(f"attachment {side} only {ar:.0f} cm2")
        print(f"attachment: distance to the kidney median {np.median(d):.1f}, max {d.max():.1f} mm; "
              f"kidney voxels inside the viscera region: {100 * inside:.1f} %")
        if d.max() > 25:
            bad.append("attachment far from the kidneys")
        if inside < 0.9:
            bad.append("kidneys are not inside the viscera region")
    return bad


def gate_checks(ch, what, need_rest=True):
    bad = [f"{what}: {f}" for f in ch.get("flags", []) if need_rest or not f.startswith("not at rest")]
    if ch.get("inverted"):
        bad.append(f"{what}: {ch['inverted']} inverted tets")
    return bad


def hold_inversions(d, what="insufflation"):
    """Rule of 2026-12-24 (Adrian): no inverted tets during the whole final hold = every step at full load.
    Returns {steps, bad, max, first_t} or None without a diagnosis file."""
    f = Path(d) / f"diag_{what}.json"
    if not f.is_file():
        return None
    hold = [q for q in json.loads(f.read_text()) if q["load"] >= 1.0]
    bad = [q for q in hold if q["inverted"]]
    return {"steps": len(hold), "bad": len(bad), "max": max((q["inverted"] for q in bad), default=0),
            "first_t": bad[0]["t"] if bad else None}


def gate_sim(cfg, name, mode):
    d = out_dir(cfg) / "sim" / name
    if not (d / "result.npz").is_file():
        return ["no result.npz"]
    ck = json.loads((d / "checks.json").read_text())
    r = ck["runs"]
    if mode == "gravity":  # intermediate steps only must have finished; the last check is the gravity state that is used
        bad = [] if r.get("inverse_gravity", {}).get("status", "ok") == "ok" else ["inverse gravity failed"]
        last = r["gravity_fixed_point"][-1]
        print("distance to the CT shape (mm):", [(round(h["mean_mm"], 2), round(h["max_mm"], 1)) for h in r["gravity_fixed_point"]])
        return bad + gate_checks(last["checks"], f"gravity check it{last['iteration']}")
    bad = gate_checks(r["insufflation"]["checks"], "insufflation")
    print("motion at the end:", r["insufflation"]["checks"].get("motion_mm"))
    h = hold_inversions(d)
    print("final hold (every step at full pressure):", h)
    if h is None or not h["steps"]:
        bad.append("insufflation: full pressure not reached")
    elif h["bad"]:
        bad.append(f"insufflation: inverted tets in {h['bad']} of {h['steps']} steps of the final hold (max {h['max']}, first at t = {h['first_t']:.2f} s)")
    if not ck.get("contact"):  # tied runs have no contact: penetration is expected there and only reported
        bad = [b for b in bad if "penetrate" not in b]
    return bad


def gravity_verdict(cfg, name):
    """passed | slight | failed, reasons. slight (Adrian, 2026-12-25): only the 1 mm rule is missed, by at most 5 viscera
    nodes, none deeper than 3 mm, no inverted tets. The rule itself is unchanged: slight is NOT passed, but the following
    runs still start and are labelled "FAILED: gravity step"."""
    bad = gate_sim(cfg, name, "gravity")
    if not bad:
        return "passed", []
    d = out_dir(cfg) / "sim" / name
    if not (d / "result.npz").is_file() or any("viscera penetrate the wall" not in b for b in bad):
        return "failed", bad
    c = json.loads((d / "checks.json").read_text())["runs"]["gravity_fixed_point"][-1]["checks"]
    p = c["viscera_penetration_mm"]
    ok = p["n_over_1mm"] <= 5 and p["max"] <= 3.0 and not c["inverted"]
    return ("slight" if ok else "failed"), [f"{p['n_over_1mm']} viscera nodes more than 1 mm inside the wall (max {p['max']:.2f} mm)", *bad]


def gate_gravtest(cfg, name, track):
    """Short gravity test: the tracked nodes never end up inside the wall, no inverted tets, and at the end not more than
    the slight limit of gravity_verdict (5 nodes, 3 mm)."""
    from insufflation.contact_mesh import body_of, points_in_tets
    from insufflation.sim.sofa_scene import penetration_depth, tet_volumes

    d = out_dir(cfg) / "sim" / name
    if not (d / "result.npz").is_file():
        return ["no result.npz"]
    ck, r = json.loads((d / "checks.json").read_text()), np.load(d / "result.npz")
    m = np.load(out_dir(cfg) / "mesh" / f"{ck['mesh']}.npz")
    t, fw, fa = m["tets"], m["crack_free_wall"], m["crack_free_abdo"]
    wall = t[body_of(m["tet_label"]) == 0]
    q = np.setdiff1d(np.unique(fa), np.intersect1d(fa, fw))
    s0, bad, ref = np.sign(tet_volumes(r["rest"], t)), [], np.vstack([fw, m["crack_attached_wall"]])
    if ck["runs"]["gravity_test"]["status"] != "ok":
        bad.append(ck["runs"]["gravity_test"]["status"])
    for x, tm in zip(r["frames"].astype(float), r["times"]):
        ins = points_in_tets(x, wall, x[q])
        dep = np.where(ins, np.abs(penetration_depth(x, ref, x[q])), 0.0)
        inv = int((np.sign(tet_volumes(x, t)) != s0).sum())
        tr = {int(k): (round(float(dep[q == k][0]), 2) if ins[q == k][0] else "free side") for k in track}
        print(f"t={tm:.2f} s: {int(ins.sum())} nodes inside the wall, {int((dep > 1).sum())} > 1 mm, max {dep.max():.2f} mm, "
              f"{inv} inverted tets; tracked {tr}")
    if inv:
        bad.append(f"{inv} inverted tets")
    if (dep > 1).sum() > 5 or dep.max() > 3:
        bad.append(f"{int((dep > 1).sum())} nodes > 1 mm inside the wall, max {dep.max():.2f} mm")
    bad += [f"tracked node {k} inside the wall at the end" for k in track if ins[q == k][0]]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["mesh", "gravity", "full", "gravtest"])
    ap.add_argument("--track", default="10341,10516")
    ap.add_argument("name")
    ap.add_argument("--labels-suffix", default="")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.what == "gravity":
        v, why = gravity_verdict(cfg, a.name)
        txt = {"passed": "PASSED", "failed": f"FAILED {why}",
               "slight": f"FAILED, but only slightly: {why}. The contact runs start and are labelled FAILED: gravity step"}
        print(f"GATE gravity {a.name}: {txt[v]}", flush=True)
        sys.exit(1 if v == "failed" else 0)
    if a.what == "gravtest":
        bad = gate_gravtest(cfg, a.name, [int(k) for k in a.track.split(",")])
    else:
        bad = gate_mesh(cfg, a.name, a.labels_suffix) if a.what == "mesh" else gate_sim(cfg, a.name, a.what)
    print(f"GATE {a.what} {a.name}: " + ("PASSED" if not bad else f"FAILED {sorted(set(bad))}"), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
