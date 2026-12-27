"""Debug viewer for case 03 and case 10 (track A): segmentation, mesh, simulation, problems and evaluation of every saved run.

    .venv/bin/python -m insufflation.debug_viewer [--port 8083]
Then open the port in VS Code (Ports tab) or tunnel <node>:8083.

    .venv/bin/python -m insufflation.debug_viewer --list     # which data exists, what is missing (no server)

It only reads saved files (also of failed and unfinished runs), starts no simulation and writes nothing. Runs that
finish while the viewer is open appear by themselves (checked every 30 s). Passed / failed comes from the same rules as
the report (scripts/bano_report.py, scripts/bano_gate.py).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import quick_eval as Q
from .bano import REGION_COLORS, REPO_ROOT, Grid, largest_face_component, load_config, out_dir
from .contact_mesh import FACES_OF_TET, body_of, weak_surface_nodes

sys.path.insert(0, str(REPO_ROOT / "scripts"))

MM = 0.001  # mm -> m in the 3D scene
RED, YELLOW = (214, 39, 40), (255, 200, 0)
BODIES = {1: "wall", 2: "diaphragm", 3: "abdominal viscera", 4: "thoracic viscera"}
SURF_COLOR = {"skin": (224, 190, 160), "inner wall": REGION_COLORS[1], "abdominal viscera": REGION_COLORS[3],
              "thoracic viscera": REGION_COLORS[4]}
SURF_KEY = {"skin": "skin", "inner wall": "inner_wall", "abdominal viscera": "abdominal_viscera",
            "thoracic viscera": "thoracic_viscera"}
EVAL_SURF = ("skin", "inner wall", "abdominal viscera")
TABS = ("1 Segmentation", "2 Mesh", "3 Simulation", "4 Problems", "5 Evaluation")
VMAX = 30.0  # mm, end of the error colour scale
MAX_LIST = 40  # buttons in the problem list

# ---------------------------------------------------------------- which runs belong to which Stand

STANDS = {
    1: {"title": "Stand 1 (first segmentation)", "labels": "regions/labels_pre_r1.npz", "post": "regions/post_eval_r1.npz",
        "gt": "eval/gt_surfaces_r1.npz", "pre": "eval/pre_surfaces_r1.npz", "reg": "eval/registration_r1.json", "results": "eval/r1"},
    2: {"title": "Stand 2 (pelvis corrected)", "labels": "regions/labels_pre.npz", "post": "regions/post_eval.npz",
        "gt": "eval/gt_surfaces.npz", "pre": "eval/pre_surfaces.npz", "reg": "eval/registration.json", "results": "eval"},
    3: {"title": "Stand 3 (wall corrected, final masks)", "labels": "final_masks/pre_labels.npz", "post": "final_masks/post_eval.npz",
        "gt": "eval_final/gt_surfaces.npz", "pre": "eval_final/pre_surfaces.npz", "reg": "final_masks/registration.json",
        "results": "eval_final"},
    4: {"title": "Case 10 (final masks)", "labels": "final_masks/pre_labels.npz", "post": "final_masks/post_eval.npz",
        "gt": "eval_final/gt_surfaces.npz", "pre": "eval_final/pre_surfaces.npz", "reg": "final_masks/registration.json",
        "results": "eval_final", "config": "configs/bano_case10.yaml"},
}
CASE10 = 4  # another animal with its own output folder; its runs have the same folder names as the last ones of case 03
TESTS = "Stand 3: gravity steps and short tests"
TESTS10 = "Case 10: gravity step"
NO_EVAL = (TESTS, TESTS10)  # groups without a comparison with the real CT
GROUPS = {STANDS[1]["title"]: 1, STANDS[2]["title"]: 2, STANDS[3]["title"]: 3, TESTS: 3, STANDS[4]["title"]: 4, TESTS10: 4}


@dataclass
class Entry:
    stand: int
    run: str  # folder in sim/, or baseline_pre
    label: str
    what: str  # one sentence: what was different
    note: str = ""
    group: str = ""

    def __post_init__(self):
        self.group = self.group or STANDS[self.stand]["title"]


NOTHING = "No simulation: the shape before insufflation is compared directly with the real CT after insufflation."
OLD_MESH = "This mesh was still built from the first segmentation; only the comparison with the real CT uses the corrected pelvis."
ENTRIES = [
    Entry(1, "baseline_pre", "Do nothing", NOTHING),
    Entry(1, "full_smooth2", "Bonded", "Bano's model: gravity and 12 mmHg on the wall, viscera bonded to the wall, no contact."),
    Entry(2, "baseline_pre", "Do nothing", NOTHING),
    Entry(2, "full_smooth2", "Bonded", "The same run as in Stand 1, compared with the corrected real CT masks.", OLD_MESH),
    Entry(2, "full_smooth2_pvisc2", "Variant A without contact",
          "Like bonded, but the 12 mmHg also press on the viscera (deviation from Bano).", OLD_MESH),
    Entry(2, "full_contact", "Bano with contact, first try", "First run with sliding contact; it collapsed in the second step."),
    Entry(2, "s3_full_exact_fine", "Bano with contact", "Viscera can slide: exact contact, but only viscera points against wall triangles."),
    Entry(2, "s3_full_twosided", "Bano with contact, both sides", "Like Bano with contact, but wall points are also tested against the viscera."),
    Entry(2, "s3_full_dt01", "Bano with contact, half time step", "Like Bano with contact, but with a time step of 0.01 s instead of 0.02 s."),
    Entry(3, "baseline_pre", "Do nothing", NOTHING),
    Entry(3, "iw_tied_rest", "Bonded (old mesh)", "Bano's model on the final masks, viscera bonded to the wall, no contact."),
    Entry(3, "iw_contact", "Bano with contact, before the fix", "Contact on both sides and half time step, but no edge contacts: 4 points slipped through at ridges."),
    Entry(3, "iw_contact_edge", "Bano with contact, after the fix", "Edge contacts added on the ridges of the wall; weak spots still in the mesh."),
    Entry(3, "iw_contact_edge_A", "Variant A with contact, after the fix",
          "Like Bano after the fix, but the 12 mmHg also press on the viscera (deviation from Bano)."),
    Entry(3, "nw_tied", "Bonded (repaired mesh)", "Bonded run again on the mesh without weak spots."),
    Entry(3, "sc_contact", "Bano with contact, final run", "Repaired mesh, and the same contact settings in every step, also in gravity."),
    Entry(3, "sc_contact_A", "Variant A with contact, final run", "Like the final Bano run, but the 12 mmHg also press on the viscera (deviation from Bano)."),
    Entry(3, "iw_gravity", "Gravity, old mesh", "Gravity step before the contact runs of 24 December.", group=TESTS),
    Entry(3, "test_edge_old", "Short test without edge contacts", "Restart at 1.4 s with the old settings; the points slip through again.", group=TESTS),
    Entry(3, "test_edge_new", "Short test with edge contacts", "The same restart with edge contacts.", group=TESTS),
    Entry(3, "nw_gravity", "Gravity, repaired mesh, old settings", "Gravity without edge contacts; 2 points slipped through.", group=TESTS),
    Entry(3, "gt_old0", "Gravity test 1, old settings", "Control for point 10516: it must slip through again.", group=TESTS),
    Entry(3, "gt_new0", "Gravity test 1, new settings", "Same place with the new contact settings.", group=TESTS),
    Entry(3, "gt_old1", "Gravity test 2, old settings", "Control for point 10341.", group=TESTS),
    Entry(3, "gt_new1", "Gravity test 2, new settings", "Same place with the new contact settings.", group=TESTS),
    Entry(3, "sc_gravity", "Gravity, final settings", "Gravity on the repaired mesh with the same contact settings as the insufflation.", group=TESTS),
    Entry(3, "test_sc_bano", "Short test, final settings, Bano", "Restart at 1.4 s, runs past the time where tets flipped before.", group=TESTS),
    Entry(3, "test_sc_A", "Short test, final settings, variant A", "The same with pressure on the viscera.", group=TESTS),
    Entry(4, "baseline_pre", "Do nothing", NOTHING),
    Entry(4, "nw_tied", "Bonded", "Bano's model with the same settings as in case 03: viscera bonded to the wall, no contact."),
    Entry(4, "sc_contact", "Bano with contact", "Same settings as the last run of case 03, same contact settings in every step."),
    Entry(4, "sc_contact_A", "Variant A with contact", "Like Bano with contact, but the 12 mmHg also press on the viscera (deviation from Bano)."),
    Entry(4, "sc_gravity", "Gravity", "Gravity step before the two contact runs of case 10.", group=TESTS10),
]
AUTO = re.compile(r"^(sc_|test_sc|gt_)")  # new run folders with these names are added by themselves


# ---------------------------------------------------------------- geometry helpers


def tet_volumes(x, t):
    a, b, c, d = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]], x[t[:, 3]]
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6


def boundary_faces(tets):
    """Outer faces (outward) of a set of tets."""
    if len(tets) == 0:
        return np.zeros((0, 3), int)
    f = tets[:, FACES_OF_TET].reshape(-1, 3)
    s = np.sort(f, 1).astype(np.int64)
    n = int(s.max()) + 1
    _, first, cnt = np.unique((s[:, 0] * n + s[:, 1]) * n + s[:, 2], return_index=True, return_counts=True)
    return f[first[cnt == 1]]


def nodes_inside(x, tets, q):
    """Which points x[q] lie inside one of the tets. Same test as contact_mesh.points_in_tets, but searched from the tets."""
    T = x[tets].astype(float)
    c = T.mean(1)
    r = np.linalg.norm(T - c[:, None], axis=2).max(1)
    p = x[q].astype(float)
    hits = cKDTree(p).query_ball_point(c, r * (1 + 1e-9))
    n = np.fromiter((len(h) for h in hits), int, len(hits))
    out = np.zeros(len(q), bool)
    if n.sum() == 0:
        return out
    ti, pi = np.repeat(np.arange(len(tets)), n), np.concatenate([h for h in hits if h]).astype(int)
    a = T[ti, 0]
    M = np.transpose(T[ti, 1:] - a[:, None], (0, 2, 1))
    ok = np.abs(np.linalg.det(M)) > 1e-12
    lam = np.linalg.solve(M[ok], (p[pi[ok]] - a[ok])[..., None])[..., 0]
    out[pi[ok][(lam.min(1) >= -1e-9) & (lam.sum(1) <= 1 + 1e-9)]] = True
    return out


def compact(v, f):
    u, inv = np.unique(f, return_inverse=True)
    return v[u].astype(np.float32), inv.reshape(-1, 3).astype(np.uint32)


def decimate(v, f, target=60000):
    if len(f) <= target:
        return v, f
    import fast_simplification

    return fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), 1 - target / len(f))


def error_colors(e):
    """Light yellow (0 mm) to dark red (VMAX and more); grey = not evaluated."""
    import matplotlib

    c = (matplotlib.colormaps["YlOrRd"](np.clip(np.nan_to_num(e) / VMAX, 0, 1))[:, :3] * 255).astype(np.uint8)
    c[np.isnan(e)] = 150
    return c


def queued_runs(case="bano03", max_age=20.0, _c={"t": 0.0, "names": set()}):  # noqa: B006  (small cache on purpose)
    """Names of the runs of this case (= name of its output folder) whose own job is waiting or running. bano_report.in_queue also finds runs that are only named as
    an input of another job (--reuse-gravity, --replay-from), so it is not used here."""
    if time.time() - _c["t"] > max_age:
        names = set()
        with contextlib.suppress(OSError, subprocess.SubprocessError):  # no Slurm on this machine
            q = subprocess.run(["squeue", "--me", "-h", "-t", "PENDING,RUNNING", "-o", "%i"], capture_output=True, text=True, timeout=20)
            for j in q.stdout.split():
                t = subprocess.run(["scontrol", "show", "job", "-dd", j], capture_output=True, text=True, timeout=20).stdout
                m = re.search(r"bano_step\.sbatch (?:gravity|full|gravtest) (\S+)", t)
                q = re.search(r"StdOut=\S*/(bano\d+)/logs/", t)
                if m and q:
                    names.add((q.group(1), m.group(1)))
        _c.update(t=time.time(), names=names)
    return {n for c, n in _c["names"] if c == case}


# ---------------------------------------------------------------- data


RULES = threading.Lock()  # the report module holds the queue check of one case at a time


class Store:
    """Reads the files of one case when they are needed. Small caches, nothing is written."""

    def __init__(self, cfg, stands=(1, 2, 3)):
        self.cfg, self.od, self.stands = cfg, out_dir(cfg), stands
        self.lock = threading.RLock()
        self._mesh, self._runs, self._problems, self._stand, self._gt, self._state, self._ct = {}, {}, {}, {}, {}, {}, {}

    # ---- entries
    def entries(self):
        own = [e for e in ENTRIES if e.stand in self.stands]
        known = {e.run for e in own}
        if not (self.od / "sim").is_dir():
            return own
        extra = [d.name for d in sorted((self.od / "sim").iterdir()) if d.is_dir() and AUTO.match(d.name) and d.name not in known]
        return own + [Entry(self.stands[-1], n, n, "New run, found automatically in the folder sim/.", group=TESTS if 3 in self.stands else TESTS10) for n in extra]

    def signature(self, run):
        """Changes when a file of the run or its evaluation changes."""
        s = []
        for f in (*(self.od / "sim" / run / n for n in ("result.npz", "checks.json", "fail_state.npz", "log.txt")),
                  *self.od.glob(f"eval_final/result_{run}.json"), *(self.od / "sim" / run).glob("gravity_frames_it*.npz")):
            with contextlib.suppress(OSError):
                s.append((f.name, f.stat().st_mtime_ns))
        return tuple(s)

    # ---- mesh
    def mesh(self, name):
        with self.lock:
            if name not in self._mesh:
                z = np.load(self.od / "mesh" / f"{name}.npz")
                m = {k: z[k] for k in z.files}
                m["name"] = name
                m["surf_skin"] = largest_face_component(m["surf_skin"])
                while len(self._mesh) >= 3:
                    self._mesh.pop(next(iter(self._mesh)))
                self._mesh[name] = m
            return self._mesh[name]

    def weak_spots(self, name):
        """(points, text): weak surface nodes of this mesh, or the places that were repaired in it."""
        m = self.mesh(name)
        if "weak" in m:
            return m["weak"]
        rep = json.loads((self.od / "mesh" / f"{name}.json").read_text()).get("crack") or {}
        weak = weak_surface_nodes(m["tets"])
        pts = m["points"][[int(w[0]) for w in weak]] if weak else np.zeros((0, 3))
        if rep.get("moved_weak_tets"):
            q = rep["moved_weak_tets"]
            before = self.od / "mesh" / "contact_coarse_smooth3_iw.npz"
            if before.is_file():
                z = np.load(before)  # same tets before the repair, in the same order, without the removed ones
                ca, cb = z["points"][z["tets"]].mean(1), m["points"][m["tets"]].mean(1)
                keep, removed, j = [], [], 0
                for i in range(len(ca)):
                    if j < len(cb) and np.linalg.norm(ca[i] - cb[j]) < 3:
                        keep.append(i)
                        j += 1
                    else:
                        removed.append(i)
                if j == len(cb):
                    ch = np.array(keep)[z["tet_label"][keep] != m["tet_label"]]
                    pts = np.vstack([ca[removed], ca[ch]])
            txt = (f"**Repaired:** {q['nodes']} weak spots. {q['to_wall_side'] + q['to_viscera']} tets changed sides, {q['removed']} were "
                   f"removed. Magenta points = these {len(pts)} tets. Weak spots left: {len(weak)}.")
        else:
            txt = (f"**Not repaired in this mesh.** Magenta points = {len(pts)} weak spots (surface points that belong to only 1 or 2 "
                   "tets and can fold over).")
        m["weak"] = (pts, txt)
        return m["weak"]

    # ---- runs
    def run(self, name):
        """Everything saved of one run. frames[0] is the CT shape. None for "do nothing"."""
        if name == "baseline_pre":
            return None
        with self.lock:
            sig = self.signature(name)
            if name in self._runs and self._runs[name]["sig"] == sig:
                return self._runs[name]
            d = self.od / "sim" / name
            r = {"name": name, "sig": sig, "mesh": None, "ck": {}, "diag": None, "x": None, "times": [], "labels": [], "note": ""}
            if (d / "checks.json").is_file():
                r["ck"] = json.loads((d / "checks.json").read_text())
                r["mesh"] = r["ck"].get("mesh")
            elif (d / "log.txt").is_file():
                q = re.search(r"^mesh (\S+):", (d / "log.txt").read_text(), re.M)
                r["mesh"] = q.group(1) if q else None
            for f in ("diag_insufflation.json", "diag_gravity_test.json", "diag_gravity_check_it1.json"):
                if (d / f).is_file():
                    r["diag"] = json.loads((d / f).read_text())
                    break
            frames, times, ct = [], [], None
            if r["mesh"]:
                ct = self.mesh(r["mesh"])["points"].astype(np.float32)
            r["rest"] = ct
            if (d / "result.npz").is_file():
                z = np.load(d / "result.npz")
                ct, r["rest"] = z["ct"].astype(np.float32), z["rest"].astype(np.float32)
                fr, tt = z["frames"], z["times"]
                gf = sorted(d.glob("gravity_frames_it*.npz"))
                if gf and r["ck"].get("steps") == "gravity":
                    g = np.load(gf[-1])
                    fr, tt = g["frames"], g["times"]
                frames, times = [x for x in fr], [float(t) for t in tt]
                fin = z["final"].astype(np.float32)
                if len(frames) == 0 or np.nanmax(np.abs(frames[-1] - fin)) > 1e-2 or not np.isfinite(fin).all():
                    frames.append(fin)
                    times.append(float(r["diag"][-1]["t"]) if r["diag"] else float("nan"))
            elif (d / "fail_state.npz").is_file():
                z = np.load(d / "fail_state.npz")
                frames, times = [x for x in z["frames"]] + [z["x"].astype(np.float32)], [float("nan")] * (len(z["frames"]) + 1)
            if ct is not None:
                keep = [(x, t) for x, t in zip(frames, times) if np.isfinite(x).all() and x.shape == ct.shape]
                r["x"] = [ct] + [x for x, _ in keep]
                r["times"] = [None] + [t for _, t in keep]
                r["labels"] = ["pre CT shape"] + ["last saved state, time not saved" if t != t else f"t = {t:.2f} s" for _, t in keep]
                if len(keep) < len(frames):
                    r["note"] = f"{len(frames) - len(keep)} saved states are broken (not finite) and left out. "
            n = len(r["x"] or []) - 1
            if n < 1:
                r["note"] += "**No time data:** nothing saved yet, only the pre CT shape is shown."
            elif n <= 2:
                r["note"] += "**No time data:** only the " + ("start and the last state were" if n == 2 else "final state was") + " saved."
            while len(self._runs) >= 4:
                self._runs.pop(next(iter(self._runs)))
            self._runs[name] = r
            return r

    # ---- problems
    def problems(self, name, progress=None):
        """Per saved state: inverted tets, viscera nodes inside the wall and their depth (same rules as the report)."""
        r = self.run(name)
        if r is None or not r["mesh"] or len(r["x"]) < 2:
            return None
        key = (name, r["sig"])
        if key in self._problems:
            return self._problems[key]
        from .sim.sofa_scene import penetration_depth

        m = self.mesh(r["mesh"])
        t, fw, fa = m["tets"], m["crack_free_wall"], m["crack_free_abdo"]
        aw = m.get("crack_attached_wall", np.zeros((0, 3), int))
        ref = np.vstack([fw, aw])
        q = np.setdiff1d(np.unique(fa), np.intersect1d(fa, fw))
        wall = t[body_of(m["tet_label"]) == 0]
        s0 = np.sign(tet_volumes(r["rest"].astype(float), t))
        out = {"inv": [], "pen": [], "depth": [], "n_any": []}
        for i, x in enumerate(r["x"]):
            x = x.astype(float)
            out["inv"].append(np.nonzero(np.sign(tet_volumes(x, t)) != s0)[0])
            ins = nodes_inside(x, wall, q)
            dep = np.abs(penetration_depth(x, ref, x[q[ins]])) if ins.any() else np.zeros(0)
            deep = dep > 1.0
            out["pen"].append(q[ins][deep])
            out["depth"].append(dep[deep])
            out["n_any"].append(int(ins.sum()))
            if progress:
                progress(i + 1, len(r["x"]))
        with self.lock:
            for k in [k for k in self._problems if k[0] == name]:
                self._problems.pop(k)
            while len(self._problems) >= 12:
                self._problems.pop(next(iter(self._problems)))
            self._problems[key] = out
        return out

    # ---- passed or failed
    def state(self, name):
        """(state, [reasons]) with the rules of the report."""
        if name == "baseline_pre":
            return "reference", []
        sig = self.signature(name)
        with self.lock:
            if name in self._state and self._state[name][0] == sig and not self._state[name][1].startswith(("running", "waiting")):
                return self._state[name][1:]
        try:
            with RULES:
                st, why = self._state_of(name)
        except Exception as e:  # noqa: BLE001  a half-written file must not stop the viewer
            st, why = "unknown", [f"could not be read: {e!r}"]
        with self.lock:
            self._state[name] = (sig, st, why)
        return st, why

    def _state_of(self, name):
        import bano_report as BR
        from bano_gate import gravity_verdict

        queued = queued_runs(self.od.name)
        BR.in_queue = lambda n: n in queued  # only inside this process
        d = self.od / "sim" / name
        ck = json.loads((d / "checks.json").read_text()) if (d / "checks.json").is_file() else {}
        if name in queued:
            log = BR.last_log(d, 1)
            return ("running", [log[-1].split(" max_disp")[0]] if log else ["first step not finished yet"]) if (d / "log.txt").is_file() else ("waiting in the queue", [])
        if not d.is_dir():
            return "not run", ["no files"]
        gate = None
        for f in sorted((self.od / "logs").glob("step-*.out"), key=lambda p: p.stat().st_mtime):
            with open(f, "rb") as h:
                h.seek(0, 2)
                h.seek(max(0, h.tell() - 3000))
                q = re.search(rf"^GATE gravtest {re.escape(name)}: (.*)$", h.read().decode(errors="ignore"), re.M)
            gate = q.group(1) if q else gate
        if gate:
            return ("passed", []) if gate.startswith("PASSED") else ("FAILED", re.findall(r"'([^']+)'", gate))
        if not (d / "result.npz").is_file():
            inv = ck.get("runs", {}).get("inverse_gravity", {})
            why = [f"inverse gravity: {inv['status']}"] if inv.get("status", "ok") != "ok" else ["ended without a result (crash, time limit or cancelled)"]
            return "FAILED", why
        if ck.get("steps") == "gravity":
            with contextlib.redirect_stdout(io.StringIO()):
                v, why = gravity_verdict(self.cfg, name)
            return ("passed" if v == "passed" else "FAILED"), why[:1]
        if (d / "diag_insufflation.json").is_file():
            st = BR.run_state(self.od, name)
            why = st["why"]
            if name.startswith("test_"):  # no rest needed in a short test
                why = [w for w in st.get("own_why", why) if not w.startswith("not at rest")]
                return ("FAILED" if why else "passed"), why
            return st["state"], why
        c = ck["runs"]["insufflation"]["checks"]  # older runs: only the last state was checked
        why = [f for f in c["flags"] if ck.get("contact") or "penetrate" not in f]
        return ("FAILED" if why else "passed"), why

    # ---- evaluation
    def result(self, e):
        f = self.od / STANDS[e.stand]["results"] / f"result_{e.run}.json"
        try:
            return json.loads(f.read_text()) if f.is_file() else None
        except json.JSONDecodeError:
            return None

    def gt(self, stand, surf):
        """Real surface after insufflation: (display verts, faces, search tree)."""
        k = (stand, surf)
        with self.lock:
            if k not in self._gt:
                z = np.load(self.od / STANDS[stand]["gt"])
                v, f = z[f"{SURF_KEY[surf]}_v"], z[f"{SURF_KEY[surf]}_f"]
                tree = cKDTree(Q.dense_points(v, f))
                while len(self._gt) >= 6:
                    self._gt.pop(next(iter(self._gt)))
                self._gt[k] = (*decimate(v, f), tree)
            return self._gt[k]

    def final_surface(self, e, surf):
        if e.run == "baseline_pre":
            z = np.load(self.od / STANDS[e.stand]["pre"])
            return decimate(z[f"{SURF_KEY[surf]}_v"], z[f"{SURF_KEY[surf]}_f"])
        r = self.run(e.run)
        if r is None or not r["mesh"] or len(r["x"]) < 2:
            return None
        return compact(r["x"][-1], self.mesh(r["mesh"])[f"surf_{SURF_KEY[surf]}"])

    def errors(self, e, surf):
        """Surface at the end and the distance of each vertex to the real surface (NaN outside the evaluated range)."""
        s = self.final_surface(e, surf)
        if s is None:
            return None
        v, f = s
        err = self.gt(e.stand, surf)[2].query(v)[0].astype(np.float32)
        res = self.result(e) or self.result(next(q for q in ENTRIES if q.stand == e.stand))
        if res:
            err[~Q.keep_mask(v, res["z_range"])] = np.nan
        return v, f, err

    # ---- segmentation
    def ct(self, phase):
        with self.lock:
            if phase not in self._ct:
                z = np.load(self.od / "cache" / f"work_{phase}.npz")
                self._ct[phase] = (z["ct"], Grid(z["shape"], z["spacing"], z["origin"]))
            return self._ct[phase]

    def masks(self, stand):
        with self.lock:
            if stand not in self._stand:
                s = STANDS[stand]
                pre = np.load(self.od / s["labels"])["labels"]
                z = np.load(self.od / s["post"])
                post = np.zeros(z["body"].shape, np.uint8)  # 1 rest of the body, 5 gas, 3 viscera
                post[z["body"]] = 1
                post[z["cavity"]] = 5
                post[z["abdo"]] = 3
                self._stand.clear()
                box = []  # part of the picture with the body in it, the same for both scans
                for ax in range(3):
                    k = [np.nonzero((v > 0).any(tuple(i for i in range(3) if i != ax)))[0] for v in (pre, post)]
                    box.append(slice(max(min(q[0] for q in k) - 6, 0), max(q[-1] for q in k) + 7))
                self._stand[stand] = (pre, post, np.asarray(json.loads((self.od / s["reg"]).read_text())["T_post_to_pre"]), box)
            return self._stand[stand]

    def slices(self, stand, axis, p_mm, alpha):
        """RGB slices (pre, post) at position p_mm (pre CT coordinates) with the masks; and their size in mm."""
        pre, post, T, box = self.masks(stand)
        col = np.zeros((6, 3))
        for k, c in REGION_COLORS.items():
            col[k] = c
        col[5] = (120, 220, 255)
        out = []
        for phase, lab in (("pre", pre), ("post", post)):
            ct, g = self.ct(phase)
            p = np.array(p_mm, float)
            if phase == "post":
                p = Q.apply(np.linalg.inv(T), p[None])[0]
            i = int(np.clip(round(float(g.to_index(p)[axis])), 0, ct.shape[axis] - 1))
            crop = tuple(b for k, b in enumerate(box) if k != axis)
            a, b = np.take(ct, i, axis).astype(float)[crop], np.take(lab, i, axis)[crop]
            rgb = np.repeat(np.clip((a + 200) / 500, 0, 1)[..., None] * 255, 3, 2)
            m = b > 0
            rgb[m] = (1 - alpha) * rgb[m] + alpha * col[b[m]]
            sp = np.delete(g.spacing, axis)
            if axis == 2:  # axial: front of the body on top
                rgb = rgb.transpose(1, 0, 2)
                size = (rgb.shape[1] * sp[0], rgb.shape[0] * sp[1])
            else:  # coronal, sagittal: head on top
                rgb = rgb.transpose(1, 0, 2)[::-1]
                size = (rgb.shape[1] * sp[0], rgb.shape[0] * sp[1])
            out.append((rgb.astype(np.uint8), size))
        return out

    # ---- what exists
    def inventory(self):
        rows, missing = [], []
        for e in self.entries():
            st, why = self.state(e.run)
            r = self.run(e.run)
            res = self.result(e) is not None
            n = 0 if r is None else len(r["x"] or []) - 1
            steps = bool(r and r["diag"])
            rows.append((e, st, n, steps, res))
            who = f"{e.group}, {e.label} (`{e.run}`)"
            if e.run != "baseline_pre":
                if n < 1:
                    missing.append(f"{who}: no node positions ({st})")
                elif n <= 2:
                    missing.append(f"{who}: no time data, only " + ("start and last state" if n == 2 else "the final state"))
                if n >= 1 and not steps:
                    missing.append(f"{who}: inverted tets not saved per step, counted at the saved states only")
            if not res and e.group not in NO_EVAL:
                missing.append(f"{who}: no evaluation against the real CT ({st})")
        return rows, missing


def mean_sd(res, s):
    q = (res or {}).get("metric", {}).get(SURF_KEY[s], {}).get("sim_to_gt")
    return f"{q['mean']:.1f} ± {q['sd']:.1f}" if q else "–"


def icon(st):
    c = "#0a8f3c" if st == "passed" else "#d62728" if st.startswith("FAILED") else "#999"
    return f'<span style="color:{c}">●</span>'


def table(stores, stands):
    L = ["| Run | Skin | Inner wall | Viscera | Gas (L) | Result |", "|---|---|---|---|---|---|"]
    for s in stands:
        if len(stands) > 1:
            L.append(f"| **{STANDS[s]['title']}** | | | | | |")
        gas, store = None, stores[s]
        for e in store.entries():
            if e.stand != s or e.group in NO_EVAL:
                continue
            res, (st, _) = store.result(e), store.state(e.run)
            gas = res["gt_gas_ml"] / 1000 if res else gas
            g = f"{0.0 if e.run == 'baseline_pre' else res['gas_ml'] / 1000:.1f}" if res else "–"
            L.append(f"| {e.label} | " + " | ".join(mean_sd(res, q) for q in EVAL_SURF) + f" | {g} | {icon(st)} {st} |")
        L.append(f"| Real CT | 0 | 0 | 0 | {gas:.1f} | |" if gas else "| Real CT | 0 | 0 | 0 | – | |")
    L.append("| *Bano 2012, pig 1 (paper, other animal, only for reference)* | 3.2 ± 2.2 | 3.4 ± 3.0 | 2.9 ± 3.5 | – | |")
    return "\n".join(L)


WARN10 = "> ⚠️ **Different animals:** case 03 and case 10 are two pigs. The numbers belong side by side, but they do not measure the same thing."
WARN = ("> ⚠️ **Different Stände:** these runs were compared with different masks of the real CT. A smaller number can come from the "
        "other mask, not from a better simulation.")


# ---------------------------------------------------------------- viewer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--list", action="store_true", help="print which data exists and what is missing, then stop")
    a = ap.parse_args()
    first = Store(load_config(a.config))
    stores = {1: first, 2: first, 3: first, CASE10: Store(load_config(REPO_ROOT / STANDS[CASE10]["config"]), (CASE10,))}
    if a.list:
        rows, missing = [q + w for q, w in zip(first.inventory(), stores[CASE10].inventory())]
        for e, st, n, steps, res in rows:
            print(f"{e.group[:21]:21s} | {e.run:20s} | {st:22s} | states {max(n, 0):3d} | per step {'yes' if steps else 'no ':3s} | evaluation {'yes' if res else 'no'}")
        print("\nMissing:\n" + "\n".join(f"- {m}" for m in missing))
        return
    if a.port in (8080, 8081, 8082):
        raise SystemExit("ports 8080 to 8082 belong to the other viewers")
    Viewer(stores, a.port)
    while True:
        time.sleep(3600)


class Viewer:
    def __init__(self, stores, port):
        import viser

        self.stores, self.lock = stores, threading.RLock()
        self.srv = viser.ViserServer(port=port, label="Debug viewer, case 03 and case 10")
        self.srv.scene.set_up_direction("-y")  # LPS, the pig lies on its back: front of the body is up
        self.srv.gui.configure_theme(control_width="large", show_logo=False, show_share_button=False)
        self.srv.gui.main_panel.dock_right()
        self.srv.gui.main_panel.set_width(480)
        self.srv.scene.configure_environment_map(None)  # the default light makes the error colours pale
        self.tab, self.h3d, self.buttons = TABS[0], {}, []
        self.busy, self.sel, self.job = False, None, 0
        self.centers = {}
        self.build()
        self.srv.on_client_connect(lambda c: self.camera(c))
        self.select_group()
        threading.Thread(target=self.watch, daemon=True).start()

    @property
    def s(self):
        """Files of the case that is selected."""
        return self.stores[GROUPS[self.group.value]]

    @property
    def center(self):
        """Middle of the body before insufflation, per case."""
        if self.s.od not in self.centers:
            m = self.s.masks(GROUPS[self.group.value])[0] > 0
            g = self.s.ct("pre")[1]
            k = [np.nonzero(m.any(tuple(i for i in range(3) if i != a)))[0] for a in range(3)]
            lo, hi = g.to_lps(np.array([q[0] for q in k], float)), g.to_lps(np.array([q[-1] for q in k], float))
            self.centers[self.s.od] = (lo + hi) / 2 * MM
        return self.centers[self.s.od]

    def everything(self):
        """Entries of all cases."""
        return [e for s in dict.fromkeys(self.stores.values()) for e in s.entries()]

    # ---- panel
    def build(self):
        g = self.srv.gui
        self.group = g.add_dropdown("Case and Stand", list(GROUPS), initial_value=STANDS[3]["title"])
        self.rundd = g.add_dropdown("Run", ["-"])
        self.info = g.add_markdown("")
        self.tabs = g.add_button_group("View", TABS)
        self.head = g.add_markdown("")
        self.folders = {}
        for t in TABS:
            self.folders[t] = g.add_folder(t, visible=t == self.tab)
        with self.folders[TABS[0]]:
            g.add_markdown("CT slices with the coloured masks: **left before**, **right after** insufflation (real CT). "
                           "Check whether the colours follow the organ borders.")
            self.ax = g.add_dropdown("Direction", ["axial (across)", "coronal (from the front)", "sagittal (from the side)"])
            self.pos = g.add_slider("Position (%)", 0, 100, 1, 50)
            self.alpha = g.add_slider("Mask strength", 0.0, 1.0, 0.05, 0.4)
            g.add_markdown(self.legend([("wall / rest of the body", REGION_COLORS[1]), ("diaphragm (only before)", REGION_COLORS[2]),
                                        ("abdominal viscera", REGION_COLORS[3]), ("thoracic viscera (only before)", REGION_COLORS[4]),
                                        ("CO2 gas (only after)", (120, 220, 255))]))
        with self.folders[TABS[1]]:
            g.add_markdown("The mesh that is simulated, in the shape of the CT before insufflation. Use the cut to look inside; "
                           "magenta points are weak spots (only on the part that is shown).")
            self.body = {k: g.add_checkbox(n, True) for k, n in BODIES.items()}
            self.wire = g.add_checkbox("Show mesh lines", True)
            self.cut_ax = g.add_dropdown("Cut direction", ["left / right", "front / back", "tail / head"], initial_value="left / right")
            self.cut = g.add_slider("Cut away (%)", 0, 100, 1, 50)
            self.weak = g.add_checkbox("Show weak spots", True)
            self.weak_md = g.add_markdown("")
        with self.folders[TABS[2]]:
            g.add_markdown("The simulated body from the CT shape before insufflation (0) to the inflated end state. "
                           "Move the slider or press play.")
            self.t_sim = g.add_slider("Saved state", 0, 1, 1, 0)
            self.t_md = g.add_markdown("")
            self.play = g.add_checkbox("Play", False)
            self.show = {n: g.add_checkbox(n, n != "thoracic viscera") for n in SURF_COLOR}
            self.op = {n: g.add_slider(f"Opacity {n}", 0.05, 1.0, 0.05, o) for n, o in (("skin", 0.25), ("inner wall", 0.35))}
        with self.folders[TABS[3]]:
            g.add_markdown("**Red:** tets that turned inside out. **Yellow:** viscera points more than 1 mm inside the wall. "
                           "Everything else is transparent; click an entry in the list to jump there.")
            self.t_pr = g.add_slider("Saved state", 0, 1, 1, 0)
            self.p_md = g.add_markdown("")
            self.plot_box = g.add_folder("Counts over time")
            self.list_box = g.add_folder("Problem spots")
        self.plot = None
        with self.folders[TABS[4]]:
            g.add_markdown("Colours on the simulated surface at the end: distance to the real surface after insufflation. "
                           "Light = close, dark red = 30 mm or more, grey = not evaluated.")
            import matplotlib

            c = [matplotlib.colors.to_hex(matplotlib.colormaps["YlOrRd"](q)) for q in np.linspace(0, 1, 7)]
            g.add_html(f'<div style="margin:0 1em;height:12px;background:linear-gradient(to right,{",".join(c)})"></div><div style="margin:0 1em;'
                       f'display:flex;justify-content:space-between;font-size:12px"><span>0 mm</span><span>15 mm</span><span>{VMAX:.0f} mm or more</span></div>')
            self.ev = {n: g.add_checkbox(n, n == "abdominal viscera") for n in EVAL_SURF}
            self.real = g.add_checkbox("Show the real surface (blue, transparent)", False)
            self.ev_md = g.add_markdown("")
            self.cmp = g.add_dropdown("Compare with", ["-"])
            self.cmp_md = g.add_markdown("")
            self.all = g.add_checkbox("Table: show all Stände and case 10", False)
            self.tab_md = g.add_markdown("")
        self.group.on_update(lambda _: self.select_group())
        self.rundd.on_update(lambda _: self.select_run())
        self.tabs.on_click(lambda ev: self.select_tab(ev.target.value))
        self.ax.on_update(lambda _: [self.camera(c) for c in self.srv.get_clients().values()])
        for h in (self.ax, self.pos, self.alpha, *self.body.values(), self.wire, self.cut_ax, self.cut, self.weak, self.t_sim,
                  *self.show.values(), *self.op.values(), self.t_pr, *self.ev.values(), self.real):
            h.on_update(lambda _: self.draw())
        self.all.on_update(lambda _: self.tables())
        self.cmp.on_update(lambda _: self.compare())
        self.play.on_update(lambda _: self.play.value and threading.Thread(target=self.player, daemon=True).start())

    @staticmethod
    def legend(items):
        return "  \n".join(f'<span style="color:rgb{c}">■</span> {n}' for n, c in items)

    # ---- selection
    def current(self):
        g = self.group.value  # read once: it can change while this runs
        q = [e for e in self.stores[GROUPS[g]].entries() if e.group == g]
        return next((e for e in q if e.label == self.rundd.value), q[0])

    def select_group(self):
        with self.lock:
            g = self.group.value
            opts = [e.label for e in self.stores[GROUPS[g]].entries() if e.group == g]
            old = self.rundd.value
            self.busy = True
            self.rundd.options = opts
            self.rundd.value = old if old in opts else opts[0]
            self.busy = False
        if getattr(self, "shown_od", self.s.od) != self.s.od:  # the other animal lies elsewhere in the scanner
            for c in self.srv.get_clients().values():
                self.camera(c)
        self.shown_od = self.s.od
        self.select_run()

    def select_run(self):
        if self.busy:
            return
        with self.lock:
            self.job += 1
            e = self.current()
            r = self.stores[e.stand].run(e.run)
            n = len(r["x"]) - 1 if r and r["x"] else 0
            self.busy, self.sel = True, None
            for sl in (self.t_sim, self.t_pr):
                sl.value = 0
                sl.max = max(n, 1)
                sl.disabled = n < 1
                sl.value = n
            names = ["-"] + [self.full(q) for q in self.everything() if q.group not in NO_EVAL and self.full(q) != self.full(e)]
            old = self.cmp.value
            self.cmp.options = names
            self.cmp.value = old if old in names else "-"
            self.busy = False
            self.clear_problems()
        self.header("checking …", [])
        self.draw()
        threading.Thread(target=self.slow, args=(self.job, e), daemon=True).start()

    @staticmethod
    def full(e):
        return f"Case 10: {e.label}" if e.stand == CASE10 else f"S{e.stand}: {e.label}"

    def slow(self, job, e):
        """State, tables and problem search of a newly selected run (seconds), without blocking the panel."""
        try:
            st, why = self.stores[e.stand].state(e.run)
            if job != self.job:
                return
            self.header(st, why)
            self.tables()
            self.compare()
            self.p_md.content = "Searching the problem spots in all saved states …"
            self.stores[e.stand].problems(e.run)
            if job != self.job:
                return
            with self.lock:
                self.fill_problems(e)
            self.draw()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.p_md.content = "Could not read the problem data of this run (see the terminal)."

    def header(self, st, why):
        e = self.current()
        res = self.stores[e.stand].result(e)
        L = [f"### {e.label}", f"{icon(st)} **{st}**" + (f": {'; '.join(why)}" if why else ""), "", e.what]
        if e.note:
            L += ["", f"*{e.note}*"]
        r = self.stores[e.stand].run(e.run)
        if r and r["note"]:
            L += ["", r["note"]]
        L += ["", "**Mean distance to the real CT (mm):** " + (", ".join(f"{s} {mean_sd(res, s)}" for s in EVAL_SURF) if res else "not evaluated")]
        self.info.content = "\n".join(L)

    def select_tab(self, t):
        with self.lock:
            self.tab = t
            for k, f in self.folders.items():
                f.visible = k == t
        self.draw()
        for c in self.srv.get_clients().values():
            self.camera(c)

    def camera(self, c, target=None):
        if target is not None:  # look from the front and the side, close to the spot
            t = np.asarray(target, float) * MM
            with c.atomic():
                c.camera.position = t + np.array([0.06, -0.16, -0.06])
                c.camera.look_at = t
        elif self.tab == TABS[0]:
            with c.atomic():
                c.camera.position = self.center + np.array([0, 0, -0.55 if self.ax.value.startswith("axial") else -0.75])
                c.camera.look_at = self.center
        else:
            with c.atomic():
                c.camera.position = self.center + np.array([0.5, -0.52, -0.3])
                c.camera.look_at = self.center

    # ---- 3D
    def put(self, name, add):
        """Replace one scene object. add() returns the new handle or None."""
        new = add()
        if new is None and name in self.h3d:
            self.h3d[name].remove()
        if new is None:
            self.h3d.pop(name, None)
        else:
            self.h3d[name] = new

    def mesh3d(self, name, v, f, color, opacity=None, wire=False):
        if len(f) == 0:
            return
        v, f = compact(v, f)
        self.used.add(name)
        self.put(name, lambda: self.srv.scene.add_mesh_simple(name, v * MM, f, color=color, opacity=None if opacity in (None, 1.0) else opacity,
                                                              flat_shading=wire, side="double", cast_shadow=False, receive_shadow=False))
        if wire:
            e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
            self.used.add(name + "_lines")
            self.put(name + "_lines", lambda: self.srv.scene.add_line_segments(name + "_lines", (v * MM)[e].astype(np.float32), (60, 60, 60),
                                                                              thickness=0.0004))

    def points3d(self, name, p, color, size):
        if len(p):
            self.used.add(name)
            self.put(name, lambda: self.srv.scene.add_point_cloud(name, np.asarray(p, np.float32) * MM, color, point_size=size * MM,
                                                                  point_shape="circle", point_shading="flat", precision="float32"))

    def label3d(self, name, text, p):
        self.used.add(name)
        self.put(name, lambda: self.srv.scene.add_label(name, text, position=np.asarray(p, float) * MM))

    def draw(self):
        if self.busy:
            return
        with self.lock:
            self.used = set()
            try:
                {TABS[0]: self.draw_seg, TABS[1]: self.draw_mesh, TABS[2]: self.draw_sim, TABS[3]: self.draw_problems,
                 TABS[4]: self.draw_eval}[self.tab](self.current())
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                self.head.content = "Could not draw this view (see the terminal)."
            else:
                self.head.content = f"## {self.tab}"
            for k in [k for k in self.h3d if k not in self.used]:
                self.h3d.pop(k).remove()

    def draw_seg(self, e):
        axis = {"axial": 2, "corona": 1, "sagitt": 0}[self.ax.value[:6].strip()]
        lab = self.stores[e.stand].masks(e.stand)[0]
        g = self.stores[e.stand].ct("pre")[1]
        k = np.nonzero((lab > 0).any(tuple(i for i in range(3) if i != axis)))[0]
        p = g.to_lps(np.array(g.shape) / 2.0)
        p[axis] = g.to_lps(np.full(3, k[0] + (k[-1] - k[0]) * self.pos.value / 100))[axis]
        ims = self.stores[e.stand].slices(e.stand, axis, p, self.alpha.value)
        w = max(s[0] for _, s in ims)
        for (img, size), sx, nm in zip(ims, (-1, 1), ("before (pre CT)", "after (real post CT)")):
            c = self.center + np.array([sx * (w / 2 + 10) * MM, 0, 0])
            n = f"/seg_{nm[:5].strip()}"
            self.used.add(n)
            self.put(n, lambda: self.srv.scene.add_image(n, img, size[0] * MM, size[1] * MM, position=c, cast_shadow=False, receive_shadow=False))
            self.label3d(n + "_label", nm, c / MM + np.array([-size[0] / 2, -size[1] / 2 - 12, 0]))

    def draw_mesh(self, e):
        r = self.stores[e.stand].run(e.run)
        if r is None or not r["mesh"]:
            self.weak_md.content = "This entry has no mesh (nothing was simulated)." if r is None else "No mesh known for this run yet."
            return
        m = self.stores[e.stand].mesh(r["mesh"])
        x, t, lab = m["points"], m["tets"], m["tet_label"]
        c = x[t].mean(1)
        ax = {"left / right": 0, "front / back": 1, "tail / head": 2}[self.cut_ax.value]
        lo, hi = c[:, ax].min(), c[:, ax].max()
        # cut away the side towards the camera: left (+x), front (-y), tail (-z)
        d = (hi - c[:, ax]) if ax == 0 else (c[:, ax] - lo)
        keep = d >= (hi - lo) * self.cut.value / 100
        for k, n in BODIES.items():
            if self.body[k].value:
                self.mesh3d(f"/mesh_{k}", x, boundary_faces(t[keep & (lab == k)]), REGION_COLORS[k], wire=self.wire.value)
        pts, txt = self.stores[e.stand].weak_spots(r["mesh"])
        self.weak_md.content = f"Mesh `{r['mesh']}`: {len(x)} points, {len(t)} tets.\n\n{txt}"
        if self.weak.value and len(pts):
            d = (hi - pts[:, ax]) if ax == 0 else (pts[:, ax] - lo)
            pts = pts[d >= (hi - lo) * self.cut.value / 100 - 5]
            self.points3d("/weak", pts, (230, 0, 200), 7)

    def state_x(self, r, sl):
        i = min(int(sl.value), len(r["x"]) - 1)
        return i, r["x"][i]

    def draw_sim(self, e):
        r = self.stores[e.stand].run(e.run)
        if r is None or not r["mesh"]:
            self.t_md.content = "**No time data:** nothing was simulated, only the CT shape before insufflation is shown." if r is None else r["note"]
            if r is None:
                for n in EVAL_SURF:
                    if self.show[n].value:
                        self.mesh3d(f"/sim_{n}", *self.stores[e.stand].final_surface(e, n), SURF_COLOR[n], self.op[n].value if n in self.op else None)
            return
        i, x = self.state_x(r, self.t_sim)
        d = r["diag"]
        load = ""
        if d and r["times"][i] is not None and r["times"][i] == r["times"][i] and "pressure_mmhg" in r["ck"] and r["ck"].get("steps") in ("full", "pressure"):
            q = min(d, key=lambda q: abs(q["t"] - r["times"][i]))
            load = f", pressure {r['ck']['pressure_mmhg'] * (q['load'] if r['times'][i] > 0 else 0):.1f} mmHg"
        self.t_md.content = f"State {i} of {len(r['x']) - 1}: **{r['labels'][i]}**{load}" + (f"\n\n{r['note']}" if r["note"] else "")
        m = self.stores[e.stand].mesh(r["mesh"])
        for n in SURF_COLOR:
            if self.show[n].value:
                self.mesh3d(f"/sim_{n}", x, m[f"surf_{SURF_KEY[n]}"], SURF_COLOR[n], self.op[n].value if n in self.op else None)

    def draw_problems(self, e):
        r = self.stores[e.stand].run(e.run)
        if r is None or not r["mesh"]:
            self.p_md.content = "Nothing was simulated, so there are no problem spots." if r is None else r["note"]
            return
        i, x = self.state_x(r, self.t_pr)
        m = self.stores[e.stand].mesh(r["mesh"])
        for n, o in (("skin", 0.15), ("inner wall", 0.2), ("abdominal viscera", 0.3)):
            self.mesh3d(f"/pr_{n}", x, m[f"surf_{SURF_KEY[n]}"], SURF_COLOR[n], o)
        p = self.stores[e.stand]._problems.get((e.run, r["sig"]))
        if p is None:
            return
        inv, pen, dep = p["inv"][i], p["pen"][i], p["depth"][i]
        if len(inv):
            self.mesh3d("/pr_inverted", x, m["tets"][inv][:, FACES_OF_TET].reshape(-1, 3), RED)
            self.points3d("/pr_inverted_dot", x[m["tets"][inv]].mean(1), RED, 5)
        self.points3d("/pr_inside", x[pen], YELLOW, 7)
        bonded = not r["ck"].get("contact")
        self.p_md.content = (f"State {i} of {len(r['x']) - 1}: **{r['labels'][i]}**\n\n**{len(inv)}** inverted tets, **{len(pen)}** viscera points more than "
                             f"1 mm inside the wall" + (f" (deepest {dep.max():.1f} mm)" if len(dep) else "") + f", {p['n_any'][i]} at any depth."
                             + ("\n\n*Without contact the viscera cannot be pushed back, so yellow points are expected here and do not count as failed.*"
                                if bonded else "") + (f"\n\n{r['note']}" if r["note"] else ""))
        if self.sel:
            k, idx = self.sel
            q = x[m["tets"][idx]].mean(0) if k == "tet" else x[idx]
            self.label3d("/pr_label", f"{'tet' if k == 'tet' else 'point'} {idx}", q)

    def draw_eval(self, e):
        L = []
        for n in EVAL_SURF:
            if not self.ev[n].value:
                continue
            q = self.stores[e.stand].errors(e, n)
            if q is None:
                self.ev_md.content = "No final state saved yet."
                return
            v, f, err = q
            self.used.add(f"/ev_{n}")
            col = error_colors(err)
            import trimesh

            tm = trimesh.Trimesh(v * MM, f, process=False)
            tm.visual.vertex_colors = np.c_[col, np.full(len(col), 255)].astype(np.uint8)
            name = f"/ev_{n}"
            self.put(name, lambda: self.srv.scene.add_mesh_trimesh(name, tm, cast_shadow=False, receive_shadow=False))
            L.append(f"- {n}: mean {np.nanmean(err):.1f} mm, 95 % below {np.nanpercentile(err, 95):.0f} mm, largest {np.nanmax(err):.0f} mm")
            if self.real.value:
                gv, gf, _ = self.stores[e.stand].gt(e.stand, n)
                self.mesh3d(f"/ev_real_{n}", gv, gf, (70, 110, 200), 0.3)
        if e.run == "baseline_pre":
            L.append("\n*Measured on a simplified surface for display; the exact means are at the top and in the table.*")
        self.ev_md.content = "\n".join(L) or "Switch on a surface."

    # ---- problem list and plot
    def clear_problems(self):
        for b in self.buttons:
            b.remove()
        self.buttons = []
        if self.plot is not None:
            self.plot.remove()
            self.plot = None

    def fill_problems(self, e):
        self.clear_problems()
        r = self.stores[e.stand].run(e.run)
        g = self.srv.gui
        with self.list_box:
            if r is None or not r["mesh"] or len(r["x"]) < 2:
                self.buttons.append(g.add_markdown("Nothing to list."))
                return
        p, m = self.stores[e.stand].problems(e.run), self.stores[e.stand].mesh(r["mesh"])
        last = len(r["x"]) - 1
        items = []  # sort key, text, state to show, (kind, id)
        seen = {}
        for i, ids in enumerate(p["inv"]):
            for k in ids:
                seen.setdefault(int(k), []).append(i)
        for k, st in seen.items():
            show = last if last in st else st[-1]
            items.append(((last not in st, 0, st[0]), f"tet {k}, {BODIES[int(m['tet_label'][k])]}, from {r['labels'][st[0]]}"
                          + (" to the end" if last in st else " for a while"), show, ("tet", k)))
        seen = {}
        for i, (ids, dep) in enumerate(zip(p["pen"], p["depth"])):
            for k, d in zip(ids, dep):
                seen.setdefault(int(k), []).append((float(d), i))
        for k, st in seen.items():
            d, i = max(st)
            end = [q for q in st if q[1] == last]
            items.append(((not end, 1, -(end[0][0] if end else d)), f"point {k}, " + (f"{end[0][0]:.1f} mm deep at the end" if end else
                          f"{d:.1f} mm at {r['labels'][i]}, free at the end"), last if end else i, ("point", k)))
        items.sort(key=lambda q: q[0])
        with self.list_box:
            if not items:
                self.buttons.append(g.add_markdown("No problem spots in any saved state."))
            elif len(items) > MAX_LIST:
                self.buttons.append(g.add_markdown(f"{len(items)} spots; the {MAX_LIST} most important ones (still there at the end first):"))
            for _, txt, i, key in items[:MAX_LIST]:
                b = g.add_button(txt, color="red" if key[0] == "tet" else (168, 120, 0))
                b.on_click(lambda ev, i=i, key=key: self.jump(ev, i, key))
                self.buttons.append(b)
        self.make_plot(r, p)

    def jump(self, ev, i, key):
        with self.lock:
            self.busy, self.sel = True, key
            self.t_pr.value = i
            self.busy = False
        self.draw()
        e = self.current()
        r = self.stores[e.stand].run(e.run)
        x, m = r["x"][i], self.stores[e.stand].mesh(r["mesh"])
        q = x[m["tets"][key[1]]].mean(0) if key[0] == "tet" else x[key[1]]
        for c in [ev.client] if ev.client is not None else self.srv.get_clients().values():
            self.camera(c, q)

    def make_plot(self, r, p):
        """Two small charts with one time axis: the counts differ by a factor of 100 in some runs."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        t = [None if q is None or q != q else q for q in r["times"]]
        ok = [i for i, q in enumerate(t) if q is not None]
        if len(ok) < 3:
            with self.plot_box:
                self.plot = self.srv.gui.add_markdown("**No time data**, so there is no curve. The counts of the last state are above.")
            return
        per_step = bool(r["diag"]) and abs(r["diag"][-1]["t"] - t[ok[-1]]) < 0.1
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16, subplot_titles=(
            "Inverted tets" + ("" if per_step else " (saved states only)"), "Points > 1 mm inside the wall"))
        fig.update_annotations(font_size=12)
        x1, y1 = ([q["t"] for q in r["diag"]], [q["inverted"] for q in r["diag"]]) if per_step else ([t[i] for i in ok], [len(p["inv"][i]) for i in ok])
        fig.add_trace(go.Scatter(x=x1, y=y1, mode="lines", line=dict(color="#d62728", width=2), hovertemplate="t = %{x:.2f} s: %{y} tets<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=[t[i] for i in ok], y=[len(p["pen"][i]) for i in ok], mode="lines", line=dict(color="#b8860b", width=2),
                                 hovertemplate="t = %{x:.2f} s: %{y} points<extra></extra>"), 2, 1)
        fig.update_layout(showlegend=False, margin=dict(l=45, r=10, t=30, b=40), plot_bgcolor="white", paper_bgcolor="white", font=dict(size=11, color="#444"))
        for row, y in ((1, y1), (2, [len(q) for q in p["pen"]])):
            fig.update_yaxes(rangemode="tozero", range=None if max(y) else [0, 1], gridcolor="#e8e8e8", tickformat="d", dtick=1 if max(y) < 6 else None, row=row, col=1)
        fig.update_xaxes(gridcolor="#f2f2f2")
        fig.update_xaxes(title_text="time (s)", row=2, col=1)
        with self.plot_box:
            self.plot = self.srv.gui.add_plotly(fig, aspect=1.2)

    # ---- tables
    def tables(self):
        e = self.current()
        self.tab_md.content = (WARN + "\n\n" + WARN10 + "\n\n" if self.all.value else "") + "Mean ± SD in mm, simulated to real surface\n\n" + table(
            self.stores, list(STANDS) if self.all.value else [e.stand])

    def compare(self):
        if self.busy:
            return
        e = self.current()
        o = next((q for q in self.everything() if q.group not in NO_EVAL and self.full(q) == self.cmp.value), None)
        if o is None:
            self.cmp_md.content = ""
            return
        a, b = self.stores[e.stand].result(e), self.stores[o.stand].result(o)
        L = [f"| Mean distance (mm) | {self.full(e)} | {self.full(o)} |", "|---|---|---|",
             *(f"| {s} | {mean_sd(a, s)} | {mean_sd(b, s)} |" for s in EVAL_SURF)]
        self.cmp_md.content = (WARN10 + "\n\n" if CASE10 in (e.stand, o.stand) and e.stand != o.stand else WARN + "\n\n" if e.stand != o.stand else "") + "\n".join(L)

    # ---- background
    def player(self):
        while self.play.value and self.tab == TABS[2]:
            self.t_sim.value = 0 if self.t_sim.value >= self.t_sim.max else self.t_sim.value + 1
            time.sleep(0.25)
        self.play.value = False

    def watch(self):
        """New runs and new files appear by themselves."""
        names, sig, st = None, None, None
        while True:
            try:
                e = self.current()
                n, s = [q.label for q in self.stores[e.stand].entries()], (e.run, self.stores[e.stand].signature(e.run))
                if names is not None and n != names:
                    self.select_group()
                elif sig is not None and sig[0] == s[0] and sig != s:
                    r = self.stores[e.stand]._runs.get(e.run)
                    if r and [q for q in r["sig"] if q[0] != "log.txt"] == [q for q in s[1] if q[0] != "log.txt"]:
                        self.header(*self.stores[e.stand].state(e.run))  # only the log grew
                    else:
                        time.sleep(3)  # let the job finish writing
                        self.select_run()
                elif st is not None and self.stores[e.stand].state(e.run)[0] != st:
                    self.header(*self.stores[e.stand].state(e.run))
                    self.tables()
                names, sig, st = n, (e.run, self.stores[e.stand].signature(e.run)), self.stores[e.stand].state(e.run)[0]
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            time.sleep(30)


if __name__ == "__main__":
    main()
