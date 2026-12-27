"""Report for the runs on the frozen masks (conda env `sofa`): result table, state of each run, diagnosis of failed runs.

    python scripts/bano_report.py table                 # -> <out_dir>/eval_final/report.md + report.json
    python scripts/bano_report.py docs                  # result block in docs/phase-1-track-a.md and the local findings
    python scripts/bano_report.py gravity iw_gravity    # -> <out_dir>/eval_final/gravity_<name>.md; exit 1 if it failed

The states are decided by rules fixed before the results were known (2026-12-23):
- passed: the run finished, 0 inverted tets, at rest, and (contact runs only) no viscera node > 1 mm inside the wall.
  Stricter since 2026-12-24 (Adrian, before the runs on the new mesh): no inverted tets in any step of the final hold.
- at rest: 99 % of the nodes moved less than 0.1 mm in the last 0.5 s of a finished run.
- a failed run stays in the table, marked FAILED, with the numbers of its last state.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, out_dir  # noqa: E402
from insufflation.contact_mesh import body_of, points_in_tets  # noqa: E402
from insufflation.sim.sofa_scene import penetration_depth, tet_volumes  # noqa: E402
from bano_gate import gravity_verdict, hold_inversions  # noqa: E402

REST_MM = 0.1
SURF = ("skin", "inner_wall", "abdominal_viscera")
MATERIAL = {1: "wall", 2: "diaphragm", 3: "abdominal viscera", 4: "thoracic viscera"}
DEV = "[deviation from Bano: 12 mmHg also on the viscera]"
RUNS = (("baseline_pre", '"Do nothing" (pre CT surfaces)'), ("nw_tied", "Bano, viscera bonded to the wall"),
        ("sc_contact", "Bano with contact"), ("sc_contact_A", f"Variant A with contact {DEV}"))
OUT_NAME = "bano03"  # set in main
GRAVITY = "sc_gravity"  # gravity step of the contact runs: same contact settings in every step (2026-12-25)
OLD_RUNS = (("iw_tied_rest", "Bano, viscera bonded to the wall"), ("iw_contact", "Bano with contact, without edge contacts"),
            ("iw_contact_edge", "Bano with contact"), ("iw_contact_edge_A", f"Variant A with contact {DEV}"))
TESTS = (("test_sc_bano", "load of Bano"), ("test_sc_A", "load of variant A"))


def for_case(cfg):
    """Case 03 has short tests and older runs on the old mesh; the other cases have only the final chain (same run names)."""
    global TESTS, OLD_RUNS, TITLE, VOLUME_CHECK, MARK
    no = cfg["case"].rsplit("_", 1)[-1]
    TITLE, VOLUME_CHECK, MARK = f"Case {no}", "volume_check_innerwall2.json", "sc"
    if no != "03":
        TESTS, OLD_RUNS, VOLUME_CHECK, MARK = (), (), "volume_check_innerwall.json", f"case{no}"


def in_queue(name):
    """True if the job of this run is still pending or running (sacct does not work on this cluster). Only the run's own
    job counts, not jobs that name it as an input (--reuse-gravity), and only jobs of the same case (BANO_CONFIG)."""
    q = subprocess.run(["squeue", "--me", "-h", "-t", "PENDING,RUNNING", "-o", "%i"], capture_output=True, text=True)
    for j in q.stdout.split():
        s = subprocess.run(["scontrol", "show", "job", "-dd", j], capture_output=True, text=True).stdout
        m = re.search(r"bano_step\.sbatch (?:gravity|full|gravtest) (\S+)", s)
        if m and m.group(1) == name and f"{OUT_NAME}/logs/" in s:
            return True
    return False


def span(p):
    return " ".join(f"{q} {a:.0f}..{b:.0f}" for q, a, b in zip("xyz", p.min(0), p.max(0)))


def geometry(od, mesh_name, x, rest):
    """Inverted tets per material and viscera nodes inside the wall, with positions (pre LPS, mm)."""
    m = np.load(od / "mesh" / f"{mesh_name}.npz")
    t, lab = m["tets"], m["tet_label"]
    inv = np.sign(tet_volumes(x, t)) != np.sign(tet_volumes(rest, t))
    out = {"inverted": int(inv.sum()), "inverted_where": {}}
    for k, nm in MATERIAL.items():
        s = inv & (lab == k)
        if s.any():
            out["inverted_where"][nm] = f"{int(s.sum())} at {span(rest[t[s]].mean(1))} (gravity-free shape)"
    fa, fw = m["crack_free_abdo"], m["crack_free_wall"]
    aw = m["crack_attached_wall"] if "crack_attached_wall" in m.files else np.zeros((0, 3), int)
    q = np.setdiff1d(np.unique(fa), np.intersect1d(fa.ravel(), fw.ravel()))
    ins = points_in_tets(x, t[body_of(lab) == 0], x[q])
    d = np.where(ins, np.abs(penetration_depth(x, np.vstack([fw, aw]), x[q])), 0.0)
    out["pen_max_mm"], out["pen_nodes_over_1mm"], out["pen_nodes_tested"] = float(d.max()), int((d > 1).sum()), len(q)
    if (d > 1).any():
        out["pen_where"] = span(x[q[d > 1]])
    return out


def hold_tets(od, mesh_name, r, ramp_s):
    """Which tets are inverted in the saved frames at full load, with the number of tets at their weakest node."""
    m = np.load(od / "mesh" / f"{mesh_name}.npz")
    t, lab = m["tets"], m["tet_label"]
    s0 = np.sign(tet_volumes(r["rest"], t))
    hit = np.zeros(len(t), int)
    for x, tm in zip(r["frames"], r["times"]):
        if tm >= ramp_s - 1e-6:
            hit += np.sign(tet_volumes(x, t)) != s0
    ids = np.nonzero(hit)[0]
    cnt = np.bincount(t.ravel())
    return [f"tet {k} ({MATERIAL[int(lab[k])]}, CT position {' '.join(f'{c:.0f}' for c in r['ct'][t[k]].mean(0))}, "
            f"smallest number of tets at one of its nodes {int(cnt[t[k]].min())})" for k in ids[:12]], len(ids)


def last_log(d, n=3):
    f = d / "log.txt"
    if not f.is_file():
        return []
    return [ln[:220] for ln in f.read_text().splitlines() if ln.startswith("[") and "t=" in ln][-n:]


def first_inversion(d, what):
    f = d / f"diag_{what}.json"
    if not f.is_file():
        return None
    for q in json.loads(f.read_text()):
        if q["inverted"]:
            return f"first inverted tet at t = {q['t']:.2f} s, load {100 * q['load']:.0f} % ({q['inverted']} tets)"
    return None


def run_state(od, name):
    d = od / "sim" / name
    st = {"name": name, "state": "", "why": [], "how_far": ""}
    log = last_log(d)
    if not (d / "result.npz").is_file() or "insufflation" not in _runs(d):
        if in_queue(name):
            st["state"] = "not finished yet"
        elif not log:
            st["state"] = "NOT RUN"
            st["why"] = ["the job never started (the step before it failed or it was cancelled)"]
        else:
            st["state"] = "FAILED"
            st["why"] = ["the run ended without a result (time limit, crash or cancelled); see the job files in logs/"]
            for f in ("checks.json",):
                r = _runs(d)
                if "inverse_gravity" in r and r["inverse_gravity"]["status"] != "ok":
                    st["why"] = [f"inverse gravity: {r['inverse_gravity']['status']}"]
            st["how_far"] = log[-1]
        return st
    ck = json.loads((d / "checks.json").read_text())
    c = ck["runs"]["insufflation"]["checks"]
    diag = json.loads((d / "diag_insufflation.json").read_text())
    r = np.load(d / "result.npz")
    st["contact"] = bool(ck["contact"])
    st["pressure_mmhg"] = ck["pressure_mmhg"]
    finished = c["status"] == "ok"
    st["how_far"] = (f"t = {diag[-1]['t']:.2f} s, pressure {ck['pressure_mmhg'] * diag[-1]['load']:.1f} of {ck['pressure_mmhg']:.0f} mmHg"
                     + (", finished" if finished else ", stopped early by a check"))
    if np.isfinite(r["final"]).all():
        st.update(geometry(od, ck["mesh"], r["final"], r["rest"]))
    mo = c.get("motion_mm")
    st["motion_p99_mm"] = mo["p99"] if mo else None
    st["speed_p99_mm_s"] = c.get("final_speed_p99")
    st["at_rest"] = bool(finished and mo and mo["p99"] < REST_MM)
    why = [] if finished or "inverted tets at step" in c["status"] else [c["status"]]
    if st.get("inverted", 1):
        why.append(f"{st.get('inverted', '?')} inverted tets")
    if not st["at_rest"]:
        why.append("not at rest" + (f" (99 % of the nodes moved less than {mo['p99']:.2f} mm in the last 0.5 s, limit {REST_MM} mm)" if mo else ""))
    if st["contact"] and st.get("pen_nodes_over_1mm", 1):
        why.append(f"{st.get('pen_nodes_over_1mm', '?')} viscera nodes more than 1 mm inside the wall (max {st.get('pen_max_mm', float('nan')):.1f} mm)")
    for f in c["flags"]:
        if "volume change" in f or "displacement" in f or "NaN" in f:
            why.append(f)
    st["first_inversion"] = first_inversion(d, "insufflation")
    wv = c.get("wall_nodes_in_viscera_mm")
    if st["contact"] and wv:
        st["wall_in_viscera"] = f"{wv['n_over_1mm']} wall nodes more than 1 mm inside the viscera (max {wv['max']:.1f} mm)"
    h = hold_inversions(d)
    st["hold"] = h
    if finished and h and h["bad"]:
        why = [w for w in why if not w.endswith(" inverted tets")]
        why.insert(0, f"up to {h['max']} inverted tets in {h['bad']} of {h['steps']} steps of the final hold, first at t = {h['first_t']:.2f} s")
        st["hold_tets"], st["hold_tets_n"] = hold_tets(od, ck["mesh"], r, ck["ramp_s"])
    if finished and (not h or not h["steps"]):
        why.append("full pressure not reached")
    st["why"] = list(dict.fromkeys(why))
    st["state"] = "FAILED" if why else "passed"
    if ck.get("reused_gravity_from"):
        v, gw = verdict_of(od, ck["reused_gravity_from"])
        if v != "passed":  # Adrian, 2026-12-25: such a run counts as failed, whatever its own result
            st["own_why"] = st["why"]
            st["state"] = "FAILED: gravity step"
            st["why"] = [f"gravity step `{ck['reused_gravity_from']}` missed the 1 mm rule: {gw[0]}",
                         "the run itself " + ("also failed: " + "; ".join(st["own_why"]) if why else "met all criteria")]
    return st


def verdict_of(od, name):
    import contextlib
    import io

    if in_queue(name):
        return "not finished yet", []
    if not (od / "sim" / name / "log.txt").is_file():
        return "not run", []
    if not (od / "sim" / name / "result.npz").is_file():
        return "failed", ["no result (stopped by a check, crash or time limit)"]
    with contextlib.redirect_stdout(io.StringIO()):
        return gravity_verdict(load_config(f"configs/bano_case{od.name[-2:]}.yaml"), name)


def outcome(od, states):
    """What happened, without case numbers (also used for the docs in git)."""
    v, _ = verdict_of(od, GRAVITY)
    txt = {"slight": "FAILED the 1 mm rule, but only slightly (at most 5 nodes, none deeper than 3 mm, no inverted tets); the "
                     "contact runs were started and count as failed",
           "failed": "FAILED; the contact runs were not started"}.get(v, v)
    L = [f"- Gravity step of the contact runs (`{GRAVITY}`): {txt}."]
    for name, label in RUNS[1:]:
        st = next(s for _, s in states if s["name"] == name)
        L.append(f"- {label} (`{name}`): {st['state']}.")
    return L


def masks_unchanged(od):
    r = subprocess.run(["sha256sum", "-c", str(Path(__file__).resolve().parents[1] / "configs" / f"{od.name}_final_masks.sha256")],
                       cwd=od / "final_masks", capture_output=True, text=True)
    return r.returncode == 0


def _runs(d):
    f = d / "checks.json"
    return json.loads(f.read_text()).get("runs", {}) if f.is_file() else {}


def cmd_table(cfg, od):
    ed = od / "eval_final"
    real = np.load(od / "final_masks" / "post_eval.npz")
    vox = float(np.prod(real["spacing"])) / 1e6  # litres
    v_visc_post, v_cav = real["abdo"].sum() * vox, real["cavity"].sum() * vox
    gas_mask, gas_hu = v_cav - v_visc_post, real["gas"].sum() * vox
    pz = np.load(od / "final_masks" / "pre_labels.npz")
    v_visc_pre = (pz["labels"] == 3).sum() * float(np.prod(pz["spacing"])) / 1e6
    vc = json.loads((od / "eval" / VOLUME_CHECK).read_text())["volumes"]
    dv = (vc["pre"]["tissue_ml"] - vc["post"]["tissue_ml"]) / 1000

    rows, states, gt_lift = {"new": [], "old": []}, [], None
    for name, label, grp in [(n, lb, "new") for n, lb in RUNS] + [(n, lb, "old") for n, lb in OLD_RUNS]:
        st = run_state(od, name) if name != "baseline_pre" else None
        f = ed / f"result_{name}.json"
        res = json.loads(f.read_text()) if f.is_file() else None
        if st:
            st["group"] = grp
            states.append((label if grp == "new" else f"Old mesh: {label}", st))
            if st["state"] in ("not finished yet", "NOT RUN"):
                res = None
            if st["state"] != "passed":
                label = f"**{label} [{st['state']}]**"
        cells = []
        for s in SURF:
            q = res["metric"].get(s, {}).get("sim_to_gt") if res else None
            cells.append(f"{q['q2']:.1f} / {q['mean']:.1f} ± {q['sd']:.1f}" if q else "–")
        if res:
            fl = res["front_lift_mm"]
            gt_lift = f"{fl['gt_mean']:.0f} / {fl['gt_max']:.0f}"
            cells += [f"{res['gas_ml'] / 1000:.2f}", f"{fl['sim_mean']:.0f} / {fl['sim_max']:.0f}"]
        else:
            cells += ["–", "–"]
        if st and "inverted" in st:
            h = st.get("hold") or {"bad": "?", "steps": "?"}
            cells += [f"{st['pen_max_mm']:.1f} ({st['pen_nodes_over_1mm']} of {st['pen_nodes_tested']})", f"{h['bad']} of {h['steps']}",
                      "yes" if st["at_rest"] else "no"]
        else:
            cells += ["–", "–", "–"]
        rows[grp].append(f"| {label} | " + " | ".join(cells) + " |")

    sink, real_sink = [], None
    for name, label in [*RUNS, *((n, f"Old mesh: {lb}") for n, lb in OLD_RUNS)]:
        f = ed / f"sink_{name}.json"
        if f.is_file():
            q = json.loads(f.read_text())
            real_sink = q["real"]
            st = next((s for _, s in states if s["name"] == name), None)
            mark = f" [{st['state']}]" if st and st["state"] != "passed" else ""
            sink.append(f"| {label}{mark} | " + " | ".join(f"{q['sim'][k]:.1f}" for k in ("mean", "caudal", "middle", "cranial"))
                        + f" | {q['mean_abs_difference']:.1f} |")
    if real_sink:
        sink.append("| **Real post CT** | " + " | ".join(f"{real_sink[k]:.1f}" for k in ("mean", "caudal", "middle", "cranial")) + " | 0 |")
        sink = ["## How far the top of the viscera sinks (mm, positive = away from the front wall, negative = rises)", "",
                "| Run | Mean | Caudal third | Middle third | Cranial third | Mean absolute difference to the real CT |",
                "|---|---|---|---|---|---|", *sink, "",
                "Real: post CT mask against pre CT mask. Runs: end against the start of the same run. Part of the real sinking "
                "may come from the smaller post CT mask (volume difference above).", ""]
    notes = ed / "notes.md"
    notes = [notes.read_text().strip(), ""] if notes.is_file() else []
    verdict = {g: [f"- **{lb}:** {st['state']}" + (f" ({'; '.join(st['why'])})" if st["why"] else "") for lb, st in states if st["group"] == g]
               for g in ("new", "old")}
    head = ["| Run | Skin | Inner wall | Viscera | Gas (L) | Front lift mean / max (mm) | Penetration max mm (nodes > 1 mm) | Steps with inverted tets in the final hold | At rest |",
            "|---|---|---|---|---|---|---|---|---|"]
    tests = []
    for name, label in TESTS:
        st = run_state(od, name)
        h = st.get("hold") or {}
        if "inverted" not in st:
            tests.append(f"- {label} (`{name}`): {st['state']}" + (f" ({'; '.join(st['why'])})" if st["why"] else ""))
            continue
        why = [w for w in st.get("own_why", st["why"]) if not w.startswith("not at rest")]  # no rest needed in a short test
        tests.append(f"- {label} (`{name}`): " + ("FAILED (" + "; ".join(why) + ")" if why else "passed")
                     + f". Inverted tets in {h.get('bad')} of {h.get('steps')} steps at full pressure, {st['pen_nodes_over_1mm']} viscera "
                       f"nodes more than 1 mm inside the wall, {st['how_far']}")

    L = [f"# {TITLE}, results on the frozen masks ({datetime.now():%Y-%m-%d %H:%M})", "",
         "Distances simulated surface to real post CT surface in mm: median / mean ± SD.", "",
         *(["**All runs on the new mesh** (weak spots removed)", ""] if OLD_RUNS else []), *head,
         "| Bano 2012, pig 1 (paper, other animal) | 2.7 / 3.2 ± 2.2 | 2.4 / 3.4 ± 3.0 | 1.5 / 2.9 ± 3.5 | – | – | – | – | – |",
         *rows["new"],
         f"| Real post CT | 0 | 0 | 0 | {gas_mask:.2f} (masks) / {gas_hu:.2f} (CT density) | {gt_lift or '–'} | – | – | – |", "",
         "**Passed or failed** (final hold = every step at full pressure)", "", *verdict["new"], "",
         "**Outcome**", "", *outcome(od, states),
         f"- Frozen masks unchanged (checksums): {'yes' if masks_unchanged(od) else 'NO'}.", "",
         *(["**Short test on the new mesh, before the full runs**", "", *tests, ""] if TESTS else []), *notes,
         *(["## Earlier runs on the old mesh (same rules, not directly comparable)", "", *head, *rows["old"], "", *verdict["old"], ""] if OLD_RUNS else []),
         f"**Limitation, volume difference:** the viscera mask has {v_visc_pre:.2f} L in the pre CT and {v_visc_post:.2f} L in the post "
         f"CT. Without bowel gas {dv:.2f} L remain unexplained ({100 * dv / (vc['pre']['tissue_ml'] / 1000):.0f} %). The simulation cannot "
         "lose this volume, so part of the viscera error and of the gas error comes from it. It was not corrected.", "",
         "Real gas volume: the first value is cavity mask minus viscera mask, the second counts only voxels with CO2 density. "
         "The simulated value is computed like the first one.", "",
         "Penetration of the bonded run: viscera nodes cannot slide or be pushed back in this model, so it is only reported there.",
         "At rest: 99 % of the nodes moved less than 0.1 mm in the last 0.5 s.", "", *sink, "## State of the runs", ""]
    for label, st in states:
        L.append(f"- **{label}** (`{st['name']}`): {st['state']}. {st['how_far']}")
        for w in st["why"]:
            L.append(f"  - reason: {w}")
        if st.get("first_inversion"):
            L.append(f"  - {st['first_inversion']}")
        if st.get("hold_tets"):
            L.append(f"  - inverted in the saved frames of the hold ({st['hold_tets_n']} different tets): {'; '.join(st['hold_tets'])}")
        for nm, w in st.get("inverted_where", {}).items():
            L.append(f"  - inverted, {nm}: {w}")
        if st.get("wall_in_viscera"):
            L.append(f"  - for information, not a criterion: {st['wall_in_viscera']}")
        if st.get("pen_where") and st.get("contact"):
            L.append(f"  - nodes inside the wall: {st['pen_where']}")
    if any(st["state"].startswith("FAILED") for _, st in states):
        L += ["", "A FAILED run is not a valid result. Its numbers describe the last state and must not be compared as if it had passed."]
    for f in sorted(ed.glob("gravity_*.md")):
        L += ["", f.read_text().replace("# ", "## ", 1).strip()]
    ed.mkdir(exist_ok=True)
    (ed / "report.md").write_text("\n".join(L) + "\n")
    (ed / "report.json").write_text(json.dumps([dict(st, label=lb) for lb, st in states], indent=1))
    print("\n".join(L))
    return 0


def cmd_gravity(cfg, od, name):
    from bano_gate import gate_sim

    d = od / "sim" / name
    bad = gate_sim(cfg, name, "gravity")
    v = gravity_verdict(cfg, name)[0]
    runs = _runs(d)
    L = [f"# Gravity step `{name}`: " + ("FAILED" if bad else "passed"), ""]
    if (d / "result.npz").is_file():
        h = runs["gravity_fixed_point"][-1]
        L.append(f"- Distance to the pre CT shape after the correction: mean {h['mean_mm']:.2f}, p95 {h['p95_mm']:.2f}, max {h['max_mm']:.1f} mm.")
        r = np.load(d / "result.npz")
        g = geometry(od, json.loads((d / "checks.json").read_text())["mesh"], r["final"], r["rest"])
    else:
        g = None
        if (d / "fail_state.npz").is_file():
            z = np.load(d / "fail_state.npz")
            if np.isfinite(z["x"]).all():
                g = geometry(od, json.loads((d / "checks.json").read_text())["mesh"], z["x"], z["start"])
    if g:
        L.append(f"- {g['inverted']} inverted tets; {g['pen_nodes_over_1mm']} viscera nodes more than 1 mm inside the wall (max {g['pen_max_mm']:.1f} mm).")
        L += [f"- inverted, {k}: {v}" for k, v in g["inverted_where"].items()]
        if "pen_where" in g:
            L.append(f"- nodes inside the wall: {g['pen_where']}")
    if bad:
        L += [f"- reason: {b}" for b in sorted(set(bad))]
        if "inverse_gravity" in runs:
            L.append(f"- inverse gravity: {runs['inverse_gravity']['status']}")
        for h in runs.get("gravity_fixed_point", []):
            L.append(f"- check it{h['iteration']}: {h['status']}, distance to the CT mean {h['mean_mm']:.2f} mm, max {h['max_mm']:.1f} mm")
        fi = first_inversion(d, "inverse_gravity")
        if fi:
            L.append(f"- inverse gravity: {fi}")
        L += ["- last log lines:", "```", *last_log(d, 5), "```"]
        L.append("- Missed only slightly: every run that uses this step is labelled FAILED: gravity step." if v == "slight"
                 else "- The contact runs were not started from this step.")
    (od / "eval_final").mkdir(exist_ok=True)
    (od / "eval_final" / f"gravity_{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 1 if v == "failed" else 0


def cmd_docs(cfg, od):
    """Written by the last job of the chain: states into the docs (in git, no case numbers), table into the local findings."""
    root = Path(__file__).resolve().parents[1]
    states = [(lb, run_state(od, n)) for n, lb in RUNS if n != "baseline_pre"]
    rep = (od / "eval_final" / "report.md").read_text().splitlines()
    tests = [f"- Short test, {lb} (`{n}`): " + next((ln.split("`): ")[1].split(" (")[0].split(". ")[0] for ln in rep if f"(`{n}`): " in ln), "?") + "."
             for n, lb in TESTS]
    stamp = f"{datetime.now():%Y-%m-%d %H:%M}"
    for f, body in ((root / "docs" / "phase-1-track-a.md", [f"Written by the last job of the chain, {stamp}:", "", *outcome(od, states), *tests]),
                    (root / "docs" / "local" / "phase-1-track-a-findings.md",
                     [f"Written by the last job of the chain, {stamp}. Copy of the main table in report.md:", "",
                      *[ln for ln in rep[: rep.index("**Outcome**")] if ln.startswith(("|", "- "))], "", *outcome(od, states), *[ln for ln in rep if TESTS and "(`test_sc_" in ln]])):
        s = f.read_text()
        a, b = f"<!-- result {MARK}: start -->", f"<!-- result {MARK}: end -->"
        assert s.count(a) == 1 and s.count(b) == 1, f"markers missing in {f}"
        f.write_text(s[: s.index(a) + len(a)] + "\n" + "\n".join(body) + "\n" + s[s.index(b):])
    print("docs updated")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["table", "gravity", "docs"])
    ap.add_argument("name", nargs="?", default="iw_gravity")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    od = out_dir(cfg)
    global OUT_NAME
    OUT_NAME = od.name
    for_case(cfg)
    sys.exit({"table": lambda: cmd_table(cfg, od), "docs": lambda: cmd_docs(cfg, od), "gravity": lambda: cmd_gravity(cfg, od, a.name)}[a.what]())


if __name__ == "__main__":
    main()
