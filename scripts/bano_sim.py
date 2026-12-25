"""Stage 4 driver (conda env `sofa`, activated): Bano insufflation simulation in SOFA.

    source ~/miniforge3/etc/profile.d/conda.sh && conda activate sofa
    python scripts/bano_sim.py --mesh synthetic_tied_coarse --steps pressure          # regression test
    python scripts/bano_sim.py --mesh tied_coarse --steps pressure                    # real wall, pressure only
    python scripts/bano_sim.py --mesh tied_coarse --steps gravity                     # inverse gravity only
    python scripts/bano_sim.py --mesh tied_coarse --steps full --name full_coarse     # gravity comp. + 12 mmHg
Options for the sensitivity study: --pressure-mmhg, --E-viscera, --nu-wall, --no-gravity.

Writes <out_dir>/sim/<name>/: result.npz (rest, start, final, frames, times), checks.json, log.txt,
surfaces_final.npz and surfaces_start.npz (evaluation format: <surface>_v / <surface>_f, pre LPS mm).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, out_dir, save_json, sub  # noqa: E402
from insufflation.sim import sofa_scene as S  # noqa: E402


def wall_only(m):
    """Keep wall + diaphragm tets; pressure on the whole wall side of the abdominal cavity (free + attached)."""
    keep = m["tet_label"] <= 2
    used = np.unique(m["tets"][keep])
    remap = -np.ones(len(m["points"]), np.int64)
    remap[used] = np.arange(len(used))
    out = {"points": m["points"][used], "tets": remap[m["tets"][keep]], "tet_label": m["tet_label"][keep],
           "zcut": m["zcut"]}
    cav = np.vstack([m["crack_free_wall"], m["crack_attached_wall"]])
    out["crack_free_wall"] = remap[cav]
    out["crack_free_abdo"] = np.zeros((0, 3), np.int64)
    out["surf_skin"] = remap[m["surf_skin"]]
    out["surf_inner_wall"] = remap[m["surf_inner_wall"]]
    for k in ("surf_abdominal_viscera", "surf_thoracic_viscera"):
        out[k] = np.zeros((0, 3), np.int64)
    return out


def hinge_faces(tets, faces):
    """Mask of `faces` that belong to a tet whose 4 faces are all on the boundary: it shares no face with the rest
    of the mesh and hangs on an edge or a vertex (a pinch of the slit). It has no stiffness against rotation, so
    pressure on it makes it spin away (case 03, tet 40268)."""
    keyset = {}
    for t in tets:
        for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            k = tuple(sorted(t[list(f)]))
            keyset[k] = keyset.get(k, 0) + 1
    nb = np.array([sum(keyset[tuple(sorted(t[list(f)]))] == 1 for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)))
                   for t in tets])
    owner = {}
    for ti, t in enumerate(tets):
        for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            owner.setdefault(tuple(sorted(t[list(f)])), ti)
    return np.array([nb[owner[tuple(sorted(f))]] >= 4 for f in faces], bool)


def load_mesh(cfg, name, only_wall=False):
    z = np.load(out_dir(cfg) / "mesh" / f"{name}.npz")
    m = {k: z[k] for k in z.files}
    if only_wall:
        m = wall_only(m)
    sc = cfg["sim"]
    gdir = np.asarray(sc["gravity_dir"], float)
    pf = m["crack_free_wall"].copy()
    if sc.get("flip_pressure_faces"):
        pf = pf[:, ::-1]
    mesh = {"points": m["points"], "tets": m["tets"], "tet_label": m["tet_label"], "pressure_faces": pf,
            "free_wall": m["crack_free_wall"], "free_abdo": m["crack_free_abdo"],
            "attached_wall": m.get("crack_attached_wall"),
            "fixed": S.fixed_strip(m["points"], m["surf_skin"], gdir, sc["fixed_strip_mm"]), "raw": m}
    return mesh


def closed_mesh(mesh):
    """Same nodes, but the slit is closed: duplicated viscera nodes are mapped back to the wall nodes and fixed
    (they belong to no tet then). Used for the gravity steps (pre-op state: viscera touch the wall)."""
    fa, fw = mesh["free_abdo"], mesh["free_wall"][:, ::-1]
    dup2orig = np.arange(len(mesh["points"]))
    dup2orig[fa.ravel()] = fw.ravel()
    dups = np.unique(fa[fa != fw])
    m = dict(mesh)
    m["tets"] = dup2orig[mesh["tets"]]
    m["fixed"] = np.unique(np.concatenate([mesh["fixed"], dups]))
    m["pressure_faces"] = np.zeros((0, 3), np.int64)
    m["free_wall"] = np.zeros((0, 3), np.int64)
    m["free_abdo"] = np.zeros((0, 3), np.int64)
    m.pop("contact", None)  # no collision models on the closed mesh (the duplicates are fixed and in no tet)
    m["dup2orig"] = dup2orig
    return m


def surfaces_npz(path, mesh, x):
    r = mesh["raw"]
    out = {}
    for nm in ("skin", "inner_wall", "abdominal_viscera", "thoracic_viscera"):
        f = r[f"surf_{nm}"]
        if len(f) == 0:
            continue
        u, inv = np.unique(f, return_inverse=True)
        out[f"{nm}_v"] = x[u]
        out[f"{nm}_f"] = inv.reshape(-1, 3)
    np.savez_compressed(path, **out)


def transfer_displacement(old, x0, x1, new, start):
    """Short test on a changed mesh: displacement x1 - x0 of the old mesh added to the start state of the new mesh. Per
    body the closest old node in the CT shape (almost all nodes are identical), else the mean of the 4 closest."""
    from scipy.spatial import cKDTree

    from insufflation.contact_mesh import body_of
    x, n_mean = start.copy(), 0
    bo, bn = body_of(old["tet_label"]), body_of(new["tet_label"])
    for b in (0, 1):
        io, iw = np.unique(old["tets"][bo == b]), np.unique(new["tets"][bn == b])
        d, k = cKDTree(old["points"][io]).query(new["points"][iw], k=4)
        u = (x1 - x0)[io][k]
        far = d[:, 0] > 0.5
        x[iw] = start[iw] + np.where(far[:, None], u.mean(1), u[:, 0])
        n_mean += int(far.sum())
    flips = int((np.sign(S.tet_volumes(x, new["tets"])) != np.sign(S.tet_volumes(new["points"], new["tets"]))).sum())
    return x, {"nodes": len(x), "nodes_from_mean": n_mean, "inverted": flips}


def repair_start(mesh, x, dist_mm):
    """Move viscera nodes that lie inside the wall to dist_mm in front of the closest inner wall face."""
    from insufflation.contact_mesh import body_of, points_in_tets
    fw, fa = mesh["free_wall"], mesh["free_abdo"]
    wall = mesh["tets"][body_of(mesh["tet_label"]) == 0]
    q = np.setdiff1d(np.unique(fa), np.intersect1d(fa, fw))
    bad = q[points_in_tets(x, wall, x[q])]
    x, info = x.copy(), []
    a, b, c = x[fw[:, 0]], x[fw[:, 1]], x[fw[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for i in bad:
        cp = S.closest_on_triangles(np.repeat(x[i][None], len(fw), 0), a, b, c)
        j = int(np.argmin(np.linalg.norm(cp - x[i], axis=1)))
        old, own = x[i].copy(), mesh["tets"][(mesh["tets"] == i).any(1)]
        d = {"node": int(i), "depth_mm": round(float(np.linalg.norm(cp[j] - old)), 3), "moved_mm": 0.0}
        # full distance if possible, else closer to the wall; a node that cannot be moved without inverting a tet or
        # without landing in the wall again stays where it is (reported, no abort)
        for f in (1.0, 0.5, 0.25):
            x[i] = cp[j] + f * dist_mm * n[j]
            flips = (np.sign(S.tet_volumes(x, own)) != np.sign(S.tet_volumes(mesh["points"], own))).any()
            if not flips and not points_in_tets(x, wall, x[i][None])[0]:
                d["moved_mm"] = round(float(np.linalg.norm(x[i] - old)), 3)
                break
        else:
            x[i], d["not_repaired"] = old, True
        info.append(d)
    return x, info


def prepare_contact(mesh, start, a, sc, log, summary, label):
    """The ONLY place where the contact of a load step is set up. Every step (inverse gravity, gravity checks, gravity
    test, short tests, insufflation) goes through it, so all have the same collision surfaces, models, distances, edge
    contacts and start repair. The settings are written to checks.json; a different setting stops the run."""
    if "contact" not in mesh:
        return mesh, start
    m, c = dict(mesh), dict(mesh["contact"])
    if a.repair_start:
        start, info = repair_start(mesh, start, float(c["contact_mm"]))
        summary.setdefault("repair_start", {})[label] = info
        log(f"[{label}] viscera nodes on the wrong side at the start, moved back to the free side: {info}")
    if a.contact_ridge_deg is not None:
        from insufflation.collision_surface import ridge_edges
        wf = c["wall_faces"]
        e = ridge_edges(mesh["points"], wf, a.contact_ridge_deg) | ridge_edges(start, wf, a.contact_ridge_deg)
        c["wall_ridges"] = np.array(sorted(e), np.int64)
        log(f"[{label}] edge contacts: {len(e)} ridge edges of the wall (> {a.contact_ridge_deg} deg in the CT or start shape)")
    m["contact"] = c
    h = hashlib.sha256(np.asarray(c["wall_faces"], np.int64).tobytes() + np.asarray(c["visc_faces"], np.int64).tobytes())
    sig = {"collision_surfaces": h.hexdigest()[:12], "models": {k: list(v) for k, v in c.get("models", {}).items()},
           "alarm_mm": c["alarm_mm"], "contact_mm": c["contact_mm"], "mu": c["mu"], "intersection": c["intersection"],
           "lmd_filter": c["lmd_filter"], "correction": c["correction"], "gs_iterations": c.get("gs_iterations", 1000),
           "gs_tolerance": c.get("gs_tolerance", 1e-6), "edge_contacts_above_deg": a.contact_ridge_deg,
           "start_repair": bool(a.repair_start), "dt_s": sc["dt"], "rayleigh_mass": sc["rayleigh_mass"],
           "rayleigh_stiffness": sc["rayleigh_stiffness"]}
    done = summary.setdefault("contact_settings", {})
    for other, s in done.items():
        assert s == sig, f"contact settings of '{label}' differ from '{other}': {sig} / {s}"
    done[label] = sig
    log(f"[{label}] contact settings: {json.dumps(sig)}")
    return m, start


def cavity_volume_ml(mesh, x):
    return abs(S.surface_volume(x, mesh["raw"]["surf_inner_wall"])) / 1000


def front_y(mesh, x):
    """Most anterior skin point (min y) in the middle third of the model (z)."""
    sk = np.unique(mesh["raw"]["surf_skin"])
    p = x[sk]
    z0, z1 = np.percentile(p[:, 2], [33, 66])
    s = (p[:, 2] > z0) & (p[:, 2] < z1)
    return float(p[s, 1].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mesh", default="tied_coarse")
    ap.add_argument("--steps", default="full", choices=["pressure", "gravity", "full", "gravtest"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--pressure-mmhg", type=float, default=None)
    ap.add_argument("--E-viscera", type=float, default=None)
    ap.add_argument("--nu-wall", type=float, default=None)
    ap.add_argument("--E-wall", type=float, default=None, help="override the wall E (Pa); synthetic tests only")
    ap.add_argument("--no-gravity", action="store_true")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--ramp", type=float, default=None)
    ap.add_argument("--wall-only", action="store_true")
    ap.add_argument("--solver", default=None, choices=["cg", "ldl"])
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--cg-iters", type=int, default=None)
    ap.add_argument("--settle", type=float, default=None)
    ap.add_argument("--fp-iters", type=int, default=None, help="fixed-point iterations of the gravity compensation")
    ap.add_argument("--contact", action="store_true",
                    help="stage 6: separate bodies (mesh variant contact) with frictionless Lagrangian contact")
    ap.add_argument("--record-every", type=int, default=None)
    ap.add_argument("--contact-correction", default=None, choices=["linear", "uncoupled"])
    ap.add_argument("--contact-nodes", type=int, default=None,
                    help="decimate the collision surfaces to about this many nodes per side (0 = FEM surfaces)")
    ap.add_argument("--collision-dist", type=float, default=None, help="override contact.collision_dist_mm")
    ap.add_argument("--collision-normal", type=float, default=None, help="override contact.collision_normal_deg")
    ap.add_argument("--contact-models-wall", default=None, help="collision models of the wall side, e.g. Triangle")
    ap.add_argument("--contact-models-visc", default=None, help="collision models of the viscera side, e.g. Point")
    ap.add_argument("--gravity-ramp", type=float, default=None, help="ramp of the gravity steps in s (default: --ramp)")
    ap.add_argument("--gravity-settle", type=float, default=None, help="hold time of the gravity steps in s")
    ap.add_argument("--gravity-start", default="rest", choices=["rest", "ct"],
                    help="start of the gravity check: rest = gravity-free shape, gravity ramped (stage 4); ct = CT shape "
                         "with full gravity (close to equilibrium, no large motion, bodies do not overlap)")
    ap.add_argument("--gravity-method", default="inverse", choices=["inverse", "forward"],
                    help="first guess of the gravity-free shape: inverse = Bano (-g on the CT shape); forward = "
                         "DEVIATION: 2 CT - x(+g on the CT shape), the viscera are never pushed to the front wall")
    ap.add_argument("--rest-from", default=None, help="skip the first guess: take rest_inverse_gravity.npy of this run")
    ap.add_argument("--resume-gravity", default=None, help="continue the gravity fixed point of an unfinished run (same "
                    "mesh, materials and contact settings): uses its rest_inverse_gravity.npy and gravity_state_it*.npy")
    ap.add_argument("--rayleigh-mass", type=float, default=None, help="override sim.rayleigh_mass (damping)")
    ap.add_argument("--rayleigh-stiffness", type=float, default=None, help="override sim.rayleigh_stiffness")
    ap.add_argument("--stop-speed", type=float, default=None,
                    help="stop a load step early once all nodes are slower than this (mm/s) for 5 steps at full load")
    ap.add_argument("--stop-motion", type=float, default=None,
                    help="insufflation: stop early at full load once 99 %% of the nodes moved less than this (mm) over "
                         "the last 0.5 s, but hold the full load for at least 2 s")
    ap.add_argument("--contact-ridge-deg", type=float, default=None,
                    help="add edge contacts of the wall where its collision surface forms a ridge above this angle")
    ap.add_argument("--gravity-stop-motion", type=float, default=None,
                    help="gravity steps: same rest rule as --stop-motion (at least 2 s at full gravity)")
    ap.add_argument("--gravity-test", default=None, help="--steps gravtest: RUN:IT = repeat the gravity check IT of RUN "
                    "(its gravity-free shape, start at the CT shape) for --duration s and save every --record-every steps")
    ap.add_argument("--gravity-test-start", default=None, help="gravtest: RUN:T = start at the frame at time T of this gravtest")
    ap.add_argument("--repair-start", action="store_true", help="every contact step: move viscera nodes that start on the "
                    "wrong side of the inner wall back to the free side (contact distance); contact would hold them there")
    ap.add_argument("--replay-from", default=None, help="short test: start from the saved frame of this run at --replay-t")
    ap.add_argument("--replay-t", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=None, help="threads of the exact contact correction")
    ap.add_argument("--contact-alarm", type=float, default=None, help="override contact.alarm_mm")
    ap.add_argument("--contact-dist", type=float, default=None, help="override contact.contact_mm")
    ap.add_argument("--contact-intersection", default=None, choices=["localmin", "minproximity"])
    ap.add_argument("--no-lmd-filter", action="store_true", help="LocalMinDistance without its cone filter")
    ap.add_argument("--compliance-wall-scale", type=float, default=None,
                    help="scale of the contact compliance of wall-side nodes (uncoupled correction)")
    ap.add_argument("--gravity-steps", default=None, choices=["closed", "contact"],
                    help="override contact.gravity_steps (closed: cut closed in the gravity steps; contact: as Bano)")
    ap.add_argument("--contact-models", default=None, help="collision models on both sides, e.g. Triangle,Point")
    ap.add_argument("--transient-inverted", type=int, default=None,
                    help="do not abort on up to this many inverted tets during the run (checked again at the end)")
    ap.add_argument("--pressure-on-viscera", action="store_true",
                    help="DEVIATION from Bano: the gas pressure also acts on the free viscera side of the slit")
    ap.add_argument("--no-pressure-tangent", action="store_true",
                    help="SurfacePressureForceField without its (non-symmetric) tangent stiffness; the load is then "
                         "explicit in each step. Needed for pressure on both sides of the slit (LDL blew up).")
    ap.add_argument("--reuse-gravity", default=None, help="take rest shape + gravity state from this run (same mesh "
                    "and materials only, e.g. for the pressure variations)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    sc = copy.deepcopy(cfg["sim"])
    if a.E_viscera is not None:
        sc["materials"]["abdominal_viscera"]["E"] = a.E_viscera
    if a.E_wall is not None:
        sc["materials"]["wall"]["E"] = a.E_wall
    if a.nu_wall is not None:
        sc["materials"]["wall"]["nu"] = a.nu_wall
    p_mmhg = sc["pressure_mmhg"] if a.pressure_mmhg is None else a.pressure_mmhg
    name = a.name or f"{a.mesh}_{a.steps}"
    d = out_dir(cfg) / "sim" / name
    d.mkdir(parents=True, exist_ok=True)
    logf = open(d / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    if a.ramp is not None:
        sc["ramp_s"] = a.ramp
    if a.solver:
        sc["linear_solver"] = a.solver
    if a.dt:
        sc["dt"] = a.dt
    if a.cg_iters:
        sc["cg_iterations"] = a.cg_iters
    if a.settle is not None:
        sc["settle_s"] = a.settle
    if a.record_every:
        sc["record_every"] = a.record_every
    if a.transient_inverted is not None:
        sc["max_transient_inverted"] = a.transient_inverted
    if a.rayleigh_mass is not None:
        sc["rayleigh_mass"] = a.rayleigh_mass
    if a.rayleigh_stiffness is not None:
        sc["rayleigh_stiffness"] = a.rayleigh_stiffness
    if a.stop_speed is not None:
        sc["stop_speed_mm_s"] = a.stop_speed
    if a.stop_motion is not None:
        sc["stop_motion_mm"] = a.stop_motion
    if a.no_pressure_tangent:
        sc["pressure_tangent_stiffness"] = False
    if a.fp_iters is not None:
        sc["gravity_fixed_point_iters"] = a.fp_iters
    mesh = load_mesh(cfg, a.mesh, a.wall_only)
    if a.contact:
        cc = dict(cfg["contact"])
        if a.contact_alarm is not None:
            cc["alarm_mm"] = a.contact_alarm
        if a.contact_dist is not None:
            cc["contact_mm"] = a.contact_dist
        shared = np.intersect1d(np.unique(mesh["free_wall"]), np.unique(mesh["free_abdo"]))
        okw = ~np.isin(mesh["free_wall"], shared).any(1)
        oka = ~np.isin(mesh["free_abdo"], shared).any(1)
        mesh["contact"] = {"wall_faces": mesh["free_wall"][okw], "visc_faces": mesh["free_abdo"][oka],
                           "alarm_mm": cc["alarm_mm"], "contact_mm": cc["contact_mm"], "mu": cc["mu"]}
        sc["checks"]["max_penetration_mm"] = cc["max_penetration_mm"]
        mesh["contact"]["intersection"] = a.contact_intersection or cc.get("intersection", "localmin")
        if a.transient_inverted is None and cc.get("transient_inverted") is not None:
            sc["max_transient_inverted"] = int(cc["transient_inverted"])
        if a.gravity_steps:
            cfg["contact"]["gravity_steps"] = a.gravity_steps
        if a.compliance_wall_scale is not None:
            mesh["contact"]["compliance_wall_scale"] = a.compliance_wall_scale
        mesh["contact"]["lmd_filter"] = not a.no_lmd_filter and bool(cc.get("lmd_filter", True))
        mesh["contact"]["correction"] = a.contact_correction or cc.get("correction", "linear")
        if a.contact_models:
            mods = a.contact_models.split(",")
            cc["models"] = {"wall": mods, "viscera": mods}
        for side, arg in (("wall", a.contact_models_wall), ("viscera", a.contact_models_visc)):
            if arg:
                cc["models"] = {**cc["models"], side: arg.split(",")}
        mesh["contact"]["threads"] = a.threads or int(cc.get("threads", 4))
        n_coll = cc.get("collision_nodes", 0) if a.contact_nodes is None else a.contact_nodes
        if n_coll:
            from insufflation.collision_surface import coarse_pair
            wc, vc, info = coarse_pair(mesh["points"], mesh["free_wall"][okw], mesh["free_abdo"][oka], int(n_coll),
                                       max_normal_deg=float(a.collision_normal or cc.get("collision_normal_deg", 50.0)),
                                       max_dist_mm=float(a.collision_dist or cc.get("collision_dist_mm", 4.0)))
            mesh["contact"]["wall_faces"], mesh["contact"]["visc_faces"] = wc, vc
            log(f"coarse collision surfaces: {info}")
        if cc.get("models"):
            mesh["contact"]["models"] = {"coll_wall": tuple(cc["models"]["wall"]), "coll_visc": tuple(cc["models"]["viscera"])}
        log(f"contact: {int(okw.sum())} wall / {int(oka.sum())} viscera collision triangles "
            f"({int((~okw).sum())} / {int((~oka).sum())} at shared rim nodes left out); {cc}")
    if a.pressure_on_viscera:
        # free_abdo is oriented outward of the viscera tets, like free_wall for the wall tets: same flip rule
        fa = mesh["free_abdo"]
        keep = ~hinge_faces(mesh["tets"], fa)
        log(f"pressure on viscera: {len(fa)} slit faces, {int((~keep).sum())} left out (faces of viscera tets "
            f"that share no face with the mesh: all 4 faces on the boundary, no stiffness against rotation)")
        fa = fa[keep]
        fa = fa[:, ::-1] if sc.get("flip_pressure_faces") else fa
        mesh["pressure_faces"] = np.vstack([mesh["pressure_faces"], fa])
    x_ct = mesh["points"]
    g = np.asarray(sc["gravity_dir"], float) * sc["gravity"]
    log(f"mesh {a.mesh}: {len(x_ct)} nodes, {len(mesh['tets'])} tets, fixed {len(mesh['fixed'])}, "
        f"pressure faces {len(mesh['pressure_faces'])}; materials {sc['materials']}; p={p_mmhg} mmHg; g={g}")
    summary = {"name": name, "mesh": a.mesh, "wall_only": a.wall_only, "ramp_s": sc["ramp_s"],
               "linear_solver": sc.get("linear_solver", "cg"), "dt": sc["dt"], "steps": a.steps, "args": vars(a), "rayleigh": [sc["rayleigh_mass"], sc["rayleigh_stiffness"]], "pressure_mmhg": p_mmhg, "materials": sc["materials"],
               "gravity": None if a.no_gravity else g.tolist(),
               "pressure_on_viscera": a.pressure_on_viscera, "contact": a.contact,
               "pressure_tangent_stiffness": sc.get("pressure_tangent_stiffness", True), "fixed_nodes": int(len(mesh["fixed"])), "runs": {}}
    dur = a.duration or (sc["ramp_s"] + sc["settle_s"])
    rest, start = x_ct.copy(), x_ct.copy()
    use_g = a.steps in ("gravity", "full") and not a.no_gravity

    if a.steps == "gravtest":
        run, it = a.gravity_test.split(":")
        pd = out_dir(cfg) / "sim" / run
        # RUN had 2 checks: it0 uses the first guess, the last check uses rest.npy (contact mesh without closed cut)
        rest = np.load(pd / ("rest_inverse_gravity.npy" if int(it) == 0 else "rest.npy"))
        t0 = 0.0
        if a.gravity_test_start:
            r0, t0 = a.gravity_test_start.split(":")
            z = np.load(out_dir(cfg) / "sim" / r0 / "result.npz")
            assert np.array_equal(z["rest"], rest), "other gravity-free shape"
            i = int(np.argmin(np.abs(z["times"] - float(t0))))
            start, t0 = z["frames"][i].astype(float), float(z["times"][i])
        log(f"SHORT GRAVITY TEST: gravity check it{it} of {run}, start at t = {t0:.2f} s")
        mi, start = prepare_contact(mesh, start, a, sc, log, summary, "gravity test")
        r = S.run(mi, sc, rest=rest, start=start, gravity_vec=g, gravity_ramp=False, pressure_pa=0.0, duration_s=t0 + dur,
                  ramp_s=0.0, label="gravity test", log=log, t_start=t0)
        summary["runs"]["gravity_test"] = {k: r[k] for k in ("status", "seconds", "checks")}
        save_json(d / "diag_gravity_test.json", r["diag"])
        save_json(d / "checks.json", summary)
        np.savez_compressed(d / "result.npz", rest=rest, start=start, final=r["final"], frames=r["frames"], times=r["times"], ct=x_ct)
        return

    if use_g and a.reuse_gravity:
        prev = np.load(out_dir(cfg) / "sim" / a.reuse_gravity / "result.npz")
        assert prev["rest"].shape == x_ct.shape, "mesh differs"
        rest, start = prev["rest"], prev["start"]
        if a.contact:  # start with the settings of the gravity run: prepare_contact stops if this run differs
            ps = json.loads((out_dir(cfg) / "sim" / a.reuse_gravity / "checks.json").read_text()).get("contact_settings")
            assert ps, f"{a.reuse_gravity} has no recorded contact settings (older run with other settings)"
            summary["contact_settings"] = {f"{a.reuse_gravity}: {k}": v for k, v in ps.items()}
        summary["reused_gravity_from"] = a.reuse_gravity
        log(f"reusing rest shape and gravity state from {a.reuse_gravity}")
    elif use_g:
        # Bano: inverse gravity -> gravity-free rest shape; then refine by fixed-point iterations.
        # Own choice: the slit is closed during these steps (no contact in the tied model).
        close = len(mesh["free_abdo"]) and (not a.contact or cfg["contact"].get("gravity_steps", "contact") == "closed")
        mc = closed_mesh(mesh) if close else mesh
        if close and a.contact:
            log("contact run: inverse gravity and gravity check with the cut CLOSED (viscera tied); contact from the "
                "insufflation step on [A]")
        sg = dict(sc, stop_motion_mm=a.gravity_stop_motion or 0.0, stop_motion_gravity=True)
        g_ramp = a.gravity_ramp if a.gravity_ramp is not None else sc["ramp_s"]
        g_dur = g_ramp + a.gravity_settle if a.gravity_settle is not None else g_ramp + dur - sc["ramp_s"]
        it0 = 0
        if a.resume_gravity:
            assert not close, "--resume-gravity is only for gravity steps without the closed mesh"
            pd = out_dir(cfg) / "sim" / a.resume_gravity
            rest = np.load(pd / "rest_inverse_gravity.npy")
            assert rest.shape == x_ct.shape, "mesh differs"
            while (pd / f"gravity_state_it{it0}.npy").exists() and it0 < sc["gravity_fixed_point_iters"]:
                rest = rest - (np.load(pd / f"gravity_state_it{it0}.npy") - x_ct)
                it0 += 1
            summary["resumed_gravity_from"] = {"run": a.resume_gravity, "first_iteration": it0}
            log(f"resuming the gravity fixed point of {a.resume_gravity} at iteration {it0}")
        elif a.rest_from:
            rest = np.load(out_dir(cfg) / "sim" / a.rest_from / "rest_inverse_gravity.npy")
            assert rest.shape == x_ct.shape, "mesh differs"
            summary["rest_from"] = a.rest_from
        else:
            sign = -1.0 if a.gravity_method == "inverse" else 1.0
            mi, xi = prepare_contact(mc, x_ct, a, sc, log, summary, "inverse gravity")
            r = S.run(mi, sg, rest=x_ct, start=xi, gravity_vec=sign * g, gravity_ramp=True, pressure_pa=0.0,
                      duration_s=g_dur, ramp_s=g_ramp, label=f"{a.gravity_method} gravity", log=log)
            summary["runs"]["inverse_gravity"] = {k: r[k] for k in ("status", "seconds", "checks")}
            summary["gravity_method"] = a.gravity_method
            save_json(d / "diag_inverse_gravity.json", r["diag"])
            log(f"{a.gravity_method} gravity: status {r['status']}, checks {r['checks']}")
            if r["status"] != "ok":
                log(f"STOP: {a.gravity_method} gravity failed: {r['checks']['flags']}")
                np.savez_compressed(d / "fail_state.npz", x=r["final"], start=x_ct, frames=r["frames"])
                save_json(d / "checks.json", summary)
                return
            rest = r["final"] if a.gravity_method == "inverse" else 2 * x_ct - r["final"]
            np.save(d / "rest_inverse_gravity.npy", rest)
        save_json(d / "checks.json", summary)
        if "dup2orig" in mc:
            off = x_ct - x_ct[mc["dup2orig"]]  # viscera-side duplicates keep their gap offset (0 elsewhere)
            rest = rest[mc["dup2orig"]] + (off if a.contact else 0.0)
        hist = []
        for it in range(it0, sc["gravity_fixed_point_iters"] + 1):
            from_ct = a.gravity_start == "ct"
            if from_ct:
                bad = int((np.sign(S.tet_volumes(rest, mc["tets"])) != np.sign(S.tet_volumes(x_ct, mc["tets"]))).sum())
                log(f"gravity check it{it}: rest shape has {bad} inverted tets (against the CT mesh)")
            mi, xi = prepare_contact(mc, x_ct if from_ct else rest, a, sc, log, summary, f"gravity check it{it}")
            rg = S.run(mi, sg, rest=rest, start=xi, gravity_vec=g, gravity_ramp=not from_ct,
                       pressure_pa=0.0, duration_s=g_dur, ramp_s=g_ramp if not from_ct else 0.0, label=f"gravity check it{it}", log=log)
            xg_full = rg["final"][mc["dup2orig"]] if "dup2orig" in mc else rg["final"]
            err = np.linalg.norm(xg_full - x_ct, axis=1)
            hist.append({"iteration": it, "status": rg["status"], "mean_mm": float(err.mean()),
                         "p95_mm": float(np.percentile(err, 95)), "max_mm": float(err.max()), "checks": rg["checks"]})
            log(f"gravity check it{it}: status {rg['status']}; distance to CT mean {err.mean():.2f} p95 {np.percentile(err, 95):.2f} max {err.max():.2f} mm")
            x_g = rg["final"]
            if "dup2orig" in mc:
                x_g = x_g[mc["dup2orig"]] + ((x_ct - x_ct[mc["dup2orig"]]) if a.contact else 0.0)
            if rg["status"] != "ok":
                break
            if it < sc["gravity_fixed_point_iters"]:
                rest = rest - (x_g - x_ct)
            np.save(d / f"gravity_state_it{it}.npy", x_g)
            np.savez_compressed(d / f"gravity_frames_it{it}.npz", frames=rg["frames"], times=rg["times"])
            save_json(d / f"diag_gravity_check_it{it}.json", rg["diag"])
            summary["runs"]["gravity_fixed_point"] = hist
            save_json(d / "checks.json", summary)
        summary["runs"]["gravity_fixed_point"] = hist
        start = x_g
        np.save(d / "rest.npy", rest)
    if a.steps == "gravity":
        save_json(d / "checks.json", summary)
        np.savez_compressed(d / "result.npz", rest=rest, start=start, final=start, frames=start[None].astype(np.float32),
                            times=np.zeros(1), ct=x_ct)
        surfaces_npz(d / "surfaces_final.npz", mesh, start)
        return

    if a.replay_from:
        pd = out_dir(cfg) / "sim" / a.replay_from
        prev = np.load(pd / "result.npz")
        i = int(np.argmin(np.abs(prev["times"] - a.replay_t)))
        frame, a.replay_t = prev["frames"][i].astype(float), float(prev["times"][i])
        old_mesh = json.loads((pd / "checks.json").read_text())["mesh"]
        if old_mesh == a.mesh:
            assert prev["rest"].shape == x_ct.shape and np.array_equal(prev["rest"], rest), "other gravity state"
            start = frame
        else:
            start, info = transfer_displacement(load_mesh(cfg, old_mesh), prev["start"], frame, mesh, start)
            summary["replay_transfer"] = info
            log(f"displacement of {a.replay_from} moved from mesh {old_mesh} to this mesh: {info}")
        log(f"SHORT TEST: start from {a.replay_from} at t = {a.replay_t:.2f} s with velocity 0")
        summary["replay"] = [a.replay_from, a.replay_t]
    mesh, start = prepare_contact(mesh, start, a, sc, log, summary, "insufflation")
    p_pa = p_mmhg * S.MMHG_TO_PA
    r = S.run(mesh, sc, rest=rest, start=start, gravity_vec=(g if use_g else 0 * g), gravity_ramp=False,
              pressure_pa=p_pa, duration_s=dur, ramp_s=sc["ramp_s"], label="insufflation", log=log,
              t_start=a.replay_t if a.replay_from else 0.0)
    save_json(d / "diag_insufflation.json", r["diag"])
    summary["runs"]["insufflation"] = {k: r[k] for k in ("status", "seconds", "checks")}
    v0, v1 = cavity_volume_ml(mesh, start), cavity_volume_ml(mesh, r["final"])
    summary["cavity_ml"] = {"start": v0, "final": v1}
    summary["front_y_mm"] = {"start": front_y(mesh, start), "final": front_y(mesh, r["final"])}
    summary["front_lift_mm"] = summary["front_y_mm"]["start"] - summary["front_y_mm"]["final"]
    log(f"cavity {v0:.0f} -> {v1:.0f} mL; front lift {summary['front_lift_mm']:.1f} mm; checks {r['checks']}")
    np.savez_compressed(d / "result.npz", rest=rest, start=start, final=r["final"], frames=r["frames"],
                        times=r["times"], ct=x_ct)
    surfaces_npz(d / "surfaces_final.npz", mesh, r["final"])
    surfaces_npz(d / "surfaces_start.npz", mesh, start)
    summary["ok"] = not r["checks"]["flags"]
    save_json(d / "checks.json", summary)
    log("RESULT " + ("OK" if summary["ok"] else f"FAILED CHECKS {r['checks']['flags']}"))


if __name__ == "__main__":
    main()
