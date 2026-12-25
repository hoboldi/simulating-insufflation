"""SOFA scene for the Bano 2012 reproduction (stage 4). Runs in the conda env `sofa` (activate it, see docs).

Units: mm, g, s  ->  force in g·mm/s² (= 1e-6 N), stress/pressure in g/(mm·s²) = Pa.

One mechanical object holds all regions (conforming "tied" mesh: the abdominal viscera are cut free from the
front/side wall and the diaphragm by duplicated nodes, see insufflation/meshing.py). Components as in the task:
TetrahedronFEMForceField (co-rotational, method "large", one E and nu per tetrahedron), DiagonalMass,
EulerImplicitSolver + CGLinearSolver, SurfacePressureForceField on the wall side of the slit,
FixedProjectiveConstraint on a strip of back skin.
"""

from __future__ import annotations

import time

import numpy as np

MMHG_TO_PA = 133.322

_SOFA_READY = False


def _sofa():
    global _SOFA_READY
    import Sofa
    import Sofa.Simulation
    import SofaRuntime

    if not _SOFA_READY:
        SofaRuntime.importPlugin("Sofa.Component")
        _SOFA_READY = True
    return Sofa


def tet_volumes(p, t):
    a, b, c, d = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]], p[t[:, 3]]
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def surface_volume(p, f):
    """Signed volume enclosed by triangles f (divergence theorem)."""
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def fixed_strip(points, skin_faces, gravity_dir, strip_mm, bin_mm=10.0):
    """Skin nodes within strip_mm of the most table-side skin point, per bin along z (whole length)."""
    nodes = np.unique(skin_faces)
    p = points[nodes]
    h = p @ np.asarray(gravity_dir, float)  # larger = closer to the table
    zb = np.floor((p[:, 2] - p[:, 2].min()) / bin_mm).astype(int)
    keep = np.zeros(len(nodes), bool)
    for b in np.unique(zb):
        s = zb == b
        keep[s] = h[s] >= h[s].max() - strip_mm
    return nodes[keep]


class Ramp:
    def __init__(self, ramp_s):
        self.ramp_s = max(ramp_s, 1e-9)

    def __call__(self, t):
        x = min(max(t / self.ramp_s, 0.0), 1.0)
        return x * x * (3 - 2 * x)  # smooth step


def run(mesh: dict, cfg_sim: dict, *, rest: np.ndarray, start: np.ndarray, gravity_vec, gravity_ramp: bool,
        pressure_pa: float, duration_s: float, ramp_s: float, record_every: int = 5, label: str = "",
        materials: dict | None = None, log=print, t_start: float = 0.0) -> dict:
    """Run one quasi-static load case. Returns final positions, recorded frames, diagnostics and checks.
    t_start > 0: continue the load path from this time (short tests from a saved frame, start velocity 0)."""
    Sofa = _sofa()
    p0 = np.asarray(start, float)
    tets = mesh["tets"]
    lab = mesh["tet_label"]
    mats = materials or cfg_sim["materials"]
    names = {1: "wall", 2: "diaphragm", 3: "abdominal_viscera", 4: "thoracic_viscera"}
    E = np.array([mats[names[int(x)]]["E"] for x in lab], float)
    nu = np.array([mats[names[int(x)]]["nu"] for x in lab], float)
    dt = cfg_sim["dt"]
    g = np.asarray(gravity_vec, float)

    root = Sofa.Core.Node("root")
    root.dt = dt
    root.gravity = (g * (0.0 if gravity_ramp else 1.0)).tolist()
    ct = mesh.get("contact")
    if ct:
        # stage 6: Lagrangian frictionless contact between the wall side and the viscera side of the cut
        root.addObject("FreeMotionAnimationLoop")
        csolver = root.addObject("BlockGaussSeidelConstraintSolver", maxIterations=int(ct.get("gs_iterations", 1000)),
                       tolerance=float(ct.get("gs_tolerance", 1e-6)))
        root.addObject("CollisionPipeline")
        root.addObject("BruteForceBroadPhase")
        root.addObject("BVHNarrowPhase")
        if ct.get("intersection", "localmin") == "minproximity":
            # pushes along the triangle normal, also for a point that is already slightly behind the triangle
            root.addObject("MinProximityIntersection", alarmDistance=float(ct["alarm_mm"]),
                           contactDistance=float(ct["contact_mm"]), useSurfaceNormals=True)
        else:
            root.addObject("LocalMinDistance", alarmDistance=float(ct["alarm_mm"]), contactDistance=float(ct["contact_mm"]),
                           angleCone=0.0, filterIntersection=bool(ct.get("lmd_filter", True)))
        root.addObject("CollisionResponse", response="FrictionContactConstraint", responseParams=f"mu={ct['mu']}")
    else:
        root.addObject("DefaultAnimationLoop")
    body = root.addChild("body")
    body.addObject("EulerImplicitSolver", rayleighMass=cfg_sim["rayleigh_mass"],
                   rayleighStiffness=cfg_sim["rayleigh_stiffness"])
    if cfg_sim.get("linear_solver", "cg") == "ldl":
        ldl_kw = {}
        if ct and ct.get("correction") == "linear":  # J M^-1 J^T (one solve per contact) on several threads
            ldl_kw = {"parallelInverseProduct": True, "nbThreads": int(ct.get("threads", 4))}
        body.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d", **ldl_kw)
    else:
        body.addObject("CGLinearSolver", iterations=cfg_sim["cg_iterations"], tolerance=cfg_sim["cg_tolerance"],
                       threshold=1e-20)
    body.addObject("TetrahedronSetTopologyContainer", name="topo", position=rest.tolist(), tetrahedra=tets.tolist())
    body.addObject("TetrahedronSetTopologyModifier")
    body.addObject("TetrahedronSetGeometryAlgorithms", template="Vec3d")
    mo = body.addObject("MechanicalObject", name="mo", template="Vec3d", position=p0.tolist(),
                        rest_position=rest.tolist())
    body.addObject("DiagonalMass", template="Vec3,Vec3", massDensity=cfg_sim["density"])
    body.addObject("TetrahedronFEMForceField", name="fem", method="large", youngModulus=E.tolist(),
                   poissonRatio=nu.tolist())
    if len(mesh["fixed"]):
        body.addObject("FixedProjectiveConstraint", indices=np.asarray(mesh["fixed"]).tolist())
    spf = None
    if pressure_pa != 0.0 and len(mesh["pressure_faces"]):
        pn = body.addChild("pressure")
        pn.addObject("TriangleSetTopologyContainer", triangles=mesh["pressure_faces"].tolist())
        spf = pn.addObject("SurfacePressureForceField", pressure=0.0,
                           useTangentStiffness=bool(cfg_sim.get("pressure_tangent_stiffness", True)))
    if ct:
        if ct.get("correction", "linear") == "uncoupled":
            # per-node compliance 1/m (free-mass response; the default compliance is far too small in mm/g/s)
            vt = np.abs(tet_volumes(rest, tets))
            m_node = np.zeros(len(rest))
            for k in range(4):
                np.add.at(m_node, tets[:, k], vt * cfg_sim["density"] / 4.0)
            comp = 1.0 / np.maximum(m_node, 1e-9) * float(ct.get("compliance_scale", 1.0))
            ws = float(ct.get("compliance_wall_scale", 1.0))
            if ws != 1.0 and "tet_label" in mesh:  # wall-side nodes (wall, diaphragm, thorax) answer less to contact
                from insufflation.contact_mesh import body_of
                wn = np.unique(tets[body_of(mesh["tet_label"]) == 0])
                comp[wn] *= ws
            body.addObject("UncoupledConstraintCorrection", useOdeSolverIntegrationFactors=True,
                           compliance=comp.tolist())
        else:
            body.addObject("LinearSolverConstraintCorrection")
        models = ct.get("models", {"coll_wall": ("Triangle",), "coll_visc": ("Point",)})
        ridges = ct.get("wall_ridges")
        grp = {"coll_wall": {"group": 1}, "coll_visc": {"group": 2}} if ridges is not None else {"coll_wall": {}, "coll_visc": {}}
        if ridges is not None:
            # edges only where the wall surface forms a ridge: there a sliding viscera node is above no triangle
            ridges = np.asarray(ridges)
            idx = np.unique(ridges)
            cn = body.addChild("coll_wall_ridges")
            cn.addObject("MeshTopology", position=p0[idx].tolist(), edges=np.searchsorted(idx, ridges).tolist())
            cn.addObject("MechanicalObject", template="Vec3d", position=p0[idx].tolist())
            cn.addObject("LineCollisionModel", group=1)
            cn.addObject("SubsetMapping", indices=idx.tolist())
        for nm, faces in (("coll_wall", ct["wall_faces"]), ("coll_visc", ct["visc_faces"])):
            idx = np.unique(faces)
            loc = np.searchsorted(idx, faces)
            cn = body.addChild(nm)
            cn.addObject("MeshTopology", position=p0[idx].tolist(), triangles=loc.tolist())
            cn.addObject("MechanicalObject", template="Vec3d", position=p0[idx].tolist())
            for mdl in models[nm]:
                cn.addObject(f"{mdl}CollisionModel", **grp[nm])
            cn.addObject("SubsetMapping", indices=idx.tolist())
    Sofa.Simulation.init(root)

    record_every = int(cfg_sim.get("record_every", record_every))
    ramp = Ramp(ramp_s)
    n_steps = int(round((duration_s - t_start) / dt))
    v0 = tet_volumes(rest, tets)
    sign0 = np.sign(v0)
    frames, times, diag = [p0.astype(np.float32)], [t_start], []
    t_wall = time.time()
    status = "ok"
    n_win, window, motion = max(1, int(round(0.5 / dt))), [], None
    for step in range(1, n_steps + 1):
        t = t_start + step * dt
        s = ramp(t)
        if spf is not None:
            spf.pressure.value = pressure_pa * s
        if gravity_ramp:
            root.gravity.value = (g * s).tolist()
        Sofa.Simulation.animate(root, dt)
        x = np.asarray(mo.position.value)
        v = np.asarray(mo.velocity.value)
        if not np.all(np.isfinite(x)):
            status = f"NaN at step {step}"
            break
        disp = np.linalg.norm(x - p0, axis=1)
        vol = tet_volumes(x, tets)
        inverted = int(np.sum(np.sign(vol) != sign0))
        d = {"t": round(t, 4), "load": round(s, 4), "max_disp": float(disp.max()), "max_speed": float(np.linalg.norm(v, axis=1).max()),
             "inverted": inverted, "wall_s": round(time.time() - t_wall, 2)}
        if ct:
            d["constraints"] = int(csolver.currentNumConstraints.value)
            d["gs_it"] = int(csolver.currentIterations.value)
            d["gs_err"] = float(csolver.currentError.value)
        diag.append(d)
        if step % record_every == 0 or step == n_steps:
            frames.append(x.astype(np.float32))
            times.append(t)
            extra = ""
            if ct:
                try:
                    extra = (f" constraints={csolver.findData('currentNumConstraints').value}"
                             f" gs_it={csolver.findData('currentIterations').value} gs_err={csolver.findData('currentError').value:.2e}")
                except Exception as e:  # noqa: BLE001
                    extra = f" (no solver stats: {e})"
            log(f"[{label}] t={t:.2f}s load={s:.2f} max_disp={d['max_disp']:.1f}mm max_speed={d['max_speed']:.1f}mm/s inverted={inverted} ({time.time() - t_wall:.0f}s){extra}")
        if inverted:
            # abort at once, unless transient inversions are allowed (contact runs: the pass criteria are for the
            # final state); then abort only above max_transient_inverted
            lim_inv = int(cfg_sim.get("max_transient_inverted", 0))
            if inverted > lim_inv:
                status = f"{inverted} inverted tets at step {step}"
                break
            if not diag[-2:-1] or diag[-2]["inverted"] == 0:
                log(f"[{label}] step {step}: {inverted} inverted tets (transient allowed up to {lim_inv})")
        # early stop at rest: full load and every node slower than stop_speed for 5 steps in a row (0 = off)
        stop_v = float(cfg_sim.get("stop_speed_mm_s", 0.0))
        if stop_v > 0 and t >= ramp_s and len(diag) >= 5 and all(q["max_speed"] < stop_v and q["load"] >= 1.0 for q in diag[-5:]):
            log(f"[{label}] at rest (max speed < {stop_v} mm/s for 5 steps) at t={t:.2f}s, stopped early")
            if times[-1] != t:
                frames.append(x.astype(np.float32))
                times.append(t)
            break
        # rest measured by the real motion over a window (single nodes jitter in contact, their speed never drops)
        window.append(x.copy())
        if len(window) > n_win:
            mv = np.linalg.norm(x - window.pop(0), axis=1)
            motion = {"window_s": round(n_win * dt, 3), "p50": float(np.median(mv)), "p99": float(np.percentile(mv, 99)),
                      "max": float(mv.max())}
            stop_m = float(cfg_sim.get("stop_motion_mm", 0.0))
            if step % (5 * record_every) == 0:
                log(f"[{label}] motion over {n_win * dt:.1f} s: p50 {motion['p50']:.3f} p99 {motion['p99']:.3f} max {motion['max']:.3f} mm")
            if stop_m > 0 and (pressure_pa != 0.0 or cfg_sim.get("stop_motion_gravity")) and t >= ramp_s + 2.0 and motion["p99"] < stop_m:
                log(f"[{label}] at rest (p99 motion {motion['p99']:.3f} mm over {n_win * dt:.1f} s) at t={t:.2f}s, stopped early")
                if times[-1] != t:
                    frames.append(x.astype(np.float32))
                    times.append(t)
                break
        if d["max_disp"] > cfg_sim["checks"]["max_disp_mm"]:
            status = f"displacement {d['max_disp']:.0f} mm > limit at step {step}"
            break
    x = np.asarray(mo.position.value).copy()
    v = np.asarray(mo.velocity.value).copy()
    Sofa.Simulation.unload(root)
    res = {"final": x, "frames": np.array(frames), "times": np.array(times), "diag": diag, "status": status,
           "seconds": round(time.time() - t_wall, 1), "final_speed_max": float(np.linalg.norm(v, axis=1).max()) if np.all(np.isfinite(v)) else float("nan")}
    res["checks"] = checks(mesh, rest, p0, x, v, cfg_sim, status)
    res["checks"]["motion_mm"] = motion
    return res


def checks(mesh, rest, start, x, v, cfg_sim, status) -> dict:
    """Automatic checks after a run (task: stop if one fails)."""
    c = cfg_sim["checks"]
    tets, lab = mesh["tets"], mesh["tet_label"]
    out = {"status": status, "flags": []}
    if status != "ok":
        out["flags"].append(status)
    if not np.all(np.isfinite(x)):
        out["flags"].append("NaN")
        return out
    vr, vx = tet_volumes(rest, tets), tet_volumes(x, tets)
    out["inverted"] = int(np.sum(np.sign(vx) != np.sign(vr)))
    if out["inverted"]:
        out["flags"].append(f"{out['inverted']} inverted tets")
    disp = np.linalg.norm(x - start, axis=1)
    out["max_disp_mm"] = float(disp.max())
    if out["max_disp_mm"] > c["max_disp_mm"]:
        out["flags"].append("displacement above limit")
    # volume change per region (relative to the rest shape); wall (nu 0.49) must stay below max_volume_change
    out["volume_change"] = {}
    for L, nm in {1: "wall", 2: "diaphragm", 3: "abdominal_viscera", 4: "thoracic_viscera"}.items():
        s = lab == L
        if s.any():
            out["volume_change"][nm] = float(vx[s].sum() / vr[s].sum() - 1.0)
    if abs(out["volume_change"].get("wall", 0.0)) > c["max_volume_change"]:
        out["flags"].append(f"wall volume change {100 * out['volume_change']['wall']:.1f} %")
    sp = np.linalg.norm(v, axis=1)
    out["final_speed_max"] = float(sp.max())
    out["final_speed_p99"] = float(np.percentile(sp, 99))
    if out["final_speed_p99"] > c["max_final_speed_mm_s"]:
        out["flags"].append(f"not at rest: p99 speed {out['final_speed_p99']:.1f} mm/s")
    # organs inside the wall: viscera-side slit nodes must stay on the viscera side of the wall-side faces
    if "free_wall" in mesh and len(mesh["free_wall"]) and len(mesh.get("free_abdo", [])):
        shared = np.intersect1d(np.unique(mesh["free_wall"]), np.unique(mesh["free_abdo"]))
        an = np.setdiff1d(np.unique(mesh["free_abdo"]), shared)
        ref = mesh["free_wall"]
        if mesh.get("attached_wall") is not None and len(mesh["attached_wall"]):
            ref = np.vstack([ref, mesh["attached_wall"]])  # closed inner wall surface: no open edges near the tie
        depth = penetration_depth(x, ref, x[an])
        # The sign of the closest-point test is unreliable next to ridges of the wall surface (false positives up
        # to the gap width in the meshes). A node counts as inside only if it lies in a wall-side tet; its depth
        # is then the distance to the inner wall surface.
        from insufflation.contact_mesh import body_of, points_in_tets
        inside = points_in_tets(x, mesh["tets"][body_of(mesh["tet_label"]) == 0], x[an])
        pen = np.where(inside, np.abs(depth), 0.0)
        out["viscera_nodes_inside_wall"] = int(inside.sum())  # at any depth, for information
        out["viscera_penetration_signed_test_max"] = float(np.maximum(depth, 0.0).max())
        out["viscera_penetration_mm"] = {"max": float(pen.max()), "p99": float(np.percentile(pen, 99)),
                                         "n_over_1mm": int((pen > 1.0).sum()), "n_over_2mm": int((pen > 2.0).sum())}
        # reverse test (information, not a pass criterion): wall nodes inside viscera tets
        wn = np.setdiff1d(np.unique(mesh["free_wall"]), shared)
        ins_w = points_in_tets(x, mesh["tets"][body_of(mesh["tet_label"]) == 1], x[wn])
        dw = np.where(ins_w, np.abs(penetration_depth(x, mesh["free_abdo"], x[wn])), 0.0)
        out["wall_nodes_in_viscera_mm"] = {"max": float(dw.max()), "p99": float(np.percentile(dw, 99)),
                                           "n_over_1mm": int((dw > 1.0).sum()), "n_over_2mm": int((dw > 2.0).sum())}
        lim = float(c.get("max_penetration_mm", 10.0))
        if pen.max() > lim:
            out["flags"].append(f"viscera penetrate the wall by up to {pen.max():.1f} mm (limit {lim} mm)")
    return out


def closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p (all (N,3)); Ericson, Real-Time Collision Detection."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v, w = vb / denom, vc / denom
    res = a + ab * v[:, None] + ac * w[:, None]
    m = (d1 <= 0) & (d2 <= 0); res[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3); res[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6); res[m] = c[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3); res[m] = (a + ab * t[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6); res[m] = (a + ac * t[:, None])[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1e-30, (d4 - d3) + (d5 - d6))
    res[m] = (b + (c - b) * t[:, None])[m]
    return res


def penetration_depth(x, wall_faces, q, k: int = 12, radius: float = 40.0):
    """Signed depth of points q behind the surface wall_faces (oriented: normal points to the free side).
    > 0 = behind the surface (inside the wall). Uses the exact closest point among the k nearest faces; the sign
    comes from the normal of the face with the closest point. Points farther than `radius` count as 0."""
    from scipy.spatial import cKDTree

    a, b, c = x[wall_faces[:, 0]], x[wall_faces[:, 1]], x[wall_faces[:, 2]]
    cen = (a + b + c) / 3
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    k = min(k, len(wall_faces))
    _, J = cKDTree(cen).query(q, k=k)
    J = J.reshape(len(q), k)
    best_d = np.full(len(q), np.inf)
    best_s = np.zeros(len(q))
    for col in range(k):
        j = J[:, col]
        cp = closest_on_triangles(q, a[j], b[j], c[j])
        dv = q - cp
        d = np.linalg.norm(dv, axis=1)
        s = -np.einsum("ij,ij->i", dv, n[j])
        upd = d < best_d - 1e-9
        best_d[upd] = d[upd]
        best_s[upd] = np.sign(s[upd]) * d[upd]
    best_s[best_d > radius] = 0.0
    return best_s
