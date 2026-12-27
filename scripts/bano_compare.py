"""One table with two cases side by side, and a short diagnosis of every failed run (conda env `sofa`). Reads saved results only.

    BANO_CONFIG=configs/bano_case10.yaml python scripts/bano_compare.py [--ref outputs/bano03] [--no-docs]
Writes <out_dir>/eval_final/compare.md and the block between the `compare` markers in docs/local/phase-1-track-a-findings.md
(numbers of single cases stay out of git). Uses report.json, result_*.json and sink_*.json, so run bano_report.py table first.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import REPO_ROOT, load_config, out_dir  # noqa: E402
from insufflation.contact_mesh import body_of, points_in_tets  # noqa: E402
from insufflation.sim.sofa_scene import penetration_depth, tet_volumes  # noqa: E402

RUNS = (("baseline_pre", "Do nothing"), ("nw_tied", "Bonded"), ("sc_contact", "Bano, contact"), ("sc_contact_A", "Variant A, contact [deviation]"))
LIMIT = 1.0  # mm, the pass rule
NEAR_MM = 20.0  # wall nodes this close to a bad viscera node are followed over time


def read(f):
    return json.loads(f.read_text()) if f.is_file() else None


def column(od, name):
    """Cells of one run, top to bottom."""
    ed = od / "eval_final"
    st = next((s for s in read(ed / "report.json") or [] if s["name"] == name), {})
    res, sink = read(ed / f"result_{name}.json"), read(ed / f"sink_{name}.json")
    if st.get("state") in ("NOT RUN", "not finished yet"):
        res = sink = None
    out = ["–" if name == "baseline_pre" else ("passed" if st.get("state") == "passed" else f"**{st.get('state', '?')}**")]
    for s in ("skin", "inner_wall", "abdominal_viscera"):
        q = res["metric"].get(s, {}).get("sim_to_gt") if res else None
        out.append(f"{q['q2']:.1f} / {q['mean']:.1f} ± {q['sd']:.1f}" if q else "–")
    out.append(f"{res['gas_ml'] / 1000:.2f}" if res else "–")
    out.append(f"{res['front_lift_mm']['sim_mean']:.0f} / {res['front_lift_mm']['sim_max']:.0f}" if res else "–")
    out.append(f"{sink['sim']['mean']:.1f}" if sink else "–")
    h = st.get("hold") or {}
    out.append(f"{st['pen_max_mm']:.1f} ({st['pen_nodes_over_1mm']} of {st['pen_nodes_tested']})" if "pen_max_mm" in st else "–")
    out.append(f"{h.get('bad', '?')} of {h.get('steps', '?')}" if "inverted" in st else "–")
    out.append({True: "yes", False: "no"}.get(st.get("at_rest"), "–"))
    return out


def real(od):
    r = np.load(od / "final_masks" / "post_eval.npz")
    gas = (int(r["cavity"].sum()) - int(r["abdo"].sum())) * float(np.prod(r["spacing"])) / 1e6
    ed = od / "eval_final"
    fl = next((q["front_lift_mm"] for n, _ in RUNS if (q := read(ed / f"result_{n}.json"))), None)
    sk = next((q["real"] for n, _ in RUNS if (q := read(ed / f"sink_{n}.json"))), None)
    return ["–", "0", "0", "0", f"{gas:.2f}", f"{fl['gt_mean']:.0f} / {fl['gt_max']:.0f}" if fl else "–", f"{sk['mean']:.1f}" if sk else "–", "–", "–", "–"]


ROWS = ("Result", "Skin (mm)", "Inner wall (mm)", "Viscera (mm)", "Gas (L)", "Front lift mean / max (mm)", "Sinking of the viscera top, mean (mm)",
        "Penetration max mm (nodes > 1 mm)", "Steps with inverted tets at full pressure", "At rest")


def table(ods, names):
    cols, head = [], []
    for n, lb in RUNS:
        for od, c in zip(ods, names):
            cols.append(column(od, n))
            head.append(f"{lb}, {c}")
    for od, c in zip(ods, names):
        cols.append(real(od))
        head.append(f"Real post CT, {c}")
    return ["| | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|", *(f"| {r} | " + " | ".join(c[i] for c in cols) + " |" for i, r in enumerate(ROWS))]


def pos(p):
    return "(" + ", ".join(f"{c:.0f}" for c in p) + ")"


def frames_of(d, r):
    """Saved states over time: (label, times, states)."""
    if "frames" in r.files and len(r["frames"]):
        return r["times"], r["frames"]
    f = sorted(d.glob("gravity_frames_it*.npz"))
    if f:
        z = np.load(f[-1])
        k = [q for q in z.files if z[q].ndim == 3]
        t = [q for q in z.files if z[q].ndim == 1 and len(z[q]) == len(z[k[0]])]
        if k and t:
            return z[t[0]], z[k[0]]
    return np.array([np.nan]), r["final"][None]


def diagnose(od, name):
    """Which viscera nodes are inside the wall, since when and how deep; wall nodes inside the viscera; inverted tets."""
    d = od / "sim" / name
    if not (d / "log.txt").is_file():
        return ["- the job never started: nothing to diagnose"]
    ck = read(d / "checks.json") or {}
    if (d / "result.npz").is_file():
        r = np.load(d / "result.npz")
        times, states = frames_of(d, r)
        rest, final, ct = r["rest"], r["final"], r["ct"] if "ct" in r.files else r["rest"]
        states, times = [*states, final], [*times, np.nan]
    elif (d / "fail_state.npz").is_file():
        z = np.load(d / "fail_state.npz")
        rest = ct = z["start"]
        states, times = [z["x"]], [np.nan]
    else:
        log = [ln[:200] for ln in (d / "log.txt").read_text().splitlines() if ln.strip()][-3:]
        return ["- no saved state (crash, time limit or cancelled). Last log lines:", *(f"  - `{ln}`" for ln in log)]
    if not np.isfinite(states[-1]).all():
        return ["- the last state holds NaN values: the solution diverged"]
    m = np.load(od / "mesh" / f"{ck.get('mesh', 'contact_coarse_smooth4_iw')}.npz")
    t, b = m["tets"], body_of(m["tet_label"])
    fw, fa = m["crack_free_wall"], m["crack_free_abdo"]
    aw = m["crack_attached_wall"] if "crack_attached_wall" in m.files else np.zeros((0, 3), int)
    qv = np.setdiff1d(np.unique(fa), np.intersect1d(fa, fw))
    qw = np.setdiff1d(np.unique(fw), np.intersect1d(fa, fw))
    s0 = np.sign(tet_volumes(rest, t))

    def deep(x, q, body, faces):
        ins = points_in_tets(x, t[body], x[q])
        out = np.zeros(len(q))
        if ins.any():
            out[ins] = np.abs(penetration_depth(x, faces, x[q[ins]]))
        return out

    # last state: all nodes; over time: only the bad viscera nodes and the wall nodes next to them (fast)
    states = [np.asarray(x, float) for x in states]
    v1, w1 = deep(states[-1], qv, b == 0, np.vstack([fw, aw])), deep(states[-1], qw, b != 0, fa)
    top = np.argsort(-v1)[:8]
    top = top[v1[top] > LIMIT]
    nbs = np.unique(np.concatenate([np.nonzero(np.linalg.norm(ct[qw] - ct[qv[k]], axis=1) < NEAR_MM)[0] for k in top])) if len(top) else np.zeros(0, int)
    V, W = np.zeros((len(states), len(qv))), np.zeros((len(states), len(qw)))
    for i, x in enumerate(states[:-1]):
        if len(top):
            V[i, top] = deep(x, qv[top], b == 0, np.vstack([fw, aw]))
            W[i, nbs] = deep(x, qw[nbs], b != 0, fa)
    V[-1], W[-1] = v1, w1
    inv = [int((np.sign(tet_volumes(x, t)) != s0).sum()) for x in states]
    times, L = np.array(times, float), []
    bad = np.nonzero(V[-1] > LIMIT)[0]
    L.append(f"- viscera nodes more than 1 mm inside the wall in the last state: {len(bad)} of {len(qv)}" + (f", deepest {V[-1].max():.2f} mm" if len(bad) else ""))
    for k in bad[np.argsort(-V[-1][bad])][:8]:
        w = np.nonzero(V[:, k] > LIMIT)[0]
        since = f"first seen at t = {times[w[0]]:.2f} s" if np.isfinite(times[w[0]]) else "only in the last state"
        near = np.linalg.norm(ct[qw] - ct[qv[k]], axis=1)
        nb = np.nonzero(near < NEAR_MM)[0]
        nb = nb[np.argsort(-W[:, nb].max(0))] if len(nb) else nb
        over = nb[W[:, nb].max(0) > LIMIT]
        txt = f"; wall node {qw[over[0]]}, {near[over[0]]:.0f} mm away, was up to {W[:, over[0]].max():.1f} mm inside the viscera (first over 1 mm at t = {times[np.argmax(W[:, over[0]] > LIMIT)]:.2f} s)" if len(over) else ""
        L.append(f"  - node {qv[k]}, CT position {pos(ct[qv[k]])}: {V[-1, k]:.2f} mm at the end, largest {V[:, k].max():.2f} mm, {since}{txt}")
    if len(bad) > 8:
        L.append(f"  - and {len(bad) - 8} more, all within {pos(ct[qv[bad]].min(0))} to {pos(ct[qv[bad]].max(0))}")
    o = np.nonzero(W[-1] > LIMIT)[0]
    L.append(f"- wall nodes more than 1 mm inside the viscera (reported only, no pass rule): {len(o)}"
             + (f", deepest node {qw[np.argmax(W[-1])]} with {W[-1].max():.2f} mm at {pos(ct[qw[np.argmax(W[-1])]])}" if len(o) else ""))
    i = np.nonzero(inv)[0]
    L.append("- inverted tets in the saved states: " + (f"up to {max(inv)}, first at " + (f"t = {times[i[0]]:.2f} s" if np.isfinite(times[i[0]]) else "the last state") if len(i) else "none"))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ref", default="outputs/bano03")
    ap.add_argument("--no-docs", action="store_true")
    ap.add_argument("--diagnose", default=None, help="only print the diagnosis of this run")
    a = ap.parse_args()
    cfg = load_config(a.config)
    od, ref = out_dir(cfg), REPO_ROOT / a.ref
    if a.diagnose:
        print("\n".join(diagnose(od, a.diagnose)))
        return
    names = [f"case {o.name[-2:]}" for o in (ref, od)]
    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    L = [f"Written {stamp}. Distances simulated surface to real post CT surface: median / mean ± SD. Same settings in both cases.", "", *table([ref, od], names), "",
         "A FAILED run is not a valid result; its numbers describe the last state. Variant A deviates from Bano: 12 mmHg also on the viscera.",
         "The case 03 values come from its closed evaluation; nothing was computed again.", ""]
    import bano_report

    bano_report.OUT_NAME = od.name
    gv, gw = bano_report.verdict_of(od, "sc_gravity")
    states = [("Gravity step", "sc_gravity", gv, gw)] + [(s["label"], s["name"], s["state"], s["why"]) for s in read(od / "eval_final" / "report.json") or []]
    L += [f"**Why runs of {names[1]} failed** (read from the saved states; no fix, no new run)", ""]
    n = 0
    for lb, name, state, why in states:
        if state in ("passed", "not finished yet"):
            continue
        n += 1
        L += [f"*{lb}* (`{name}`): {state}" + (f". {'; '.join(why)}" if why else ""), ""]
        try:
            L += diagnose(od, name)
        except Exception as e:  # noqa: BLE001  the table must be written even if a diagnosis fails
            L.append(f"- diagnosis not possible: {type(e).__name__}: {e}")
        L.append("")
    if not n:
        L += ["No failed run.", ""]
    (od / "eval_final" / "compare.md").write_text(f"# {names[0].capitalize()} and {names[1]} side by side\n\n" + "\n".join(L) + "\n")
    print("\n".join(L))
    if a.no_docs:
        return
    f = REPO_ROOT / "docs" / "local" / "phase-1-track-a-findings.md"
    s, x, y = f.read_text(), f"<!-- compare {od.name}: start -->", f"<!-- compare {od.name}: end -->"
    assert s.count(x) == 1 and s.count(y) == 1, f"markers missing in {f}"
    f.write_text(s[: s.index(x) + len(x)] + "\n" + "\n".join(L) + "\n" + s[s.index(y):])


if __name__ == "__main__":
    main()
