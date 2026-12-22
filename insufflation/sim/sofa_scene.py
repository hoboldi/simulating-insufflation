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
        materials: dict | None = None, log=print) -> dict:
    """Run one quasi-static load case. Returns final positions, recorded frames, diagnostics and checks."""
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
    root.addObject("DefaultAnimationLoop")
    body = root.addChild("body")
    body.addObject("EulerImplicitSolver", rayleighMass=cfg_sim["rayleigh_mass"],
                   rayleighStiffness=cfg_sim["rayleigh_stiffness"])
    if cfg_sim.get("linear_solver", "cg") == "ldl":
        body.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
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
    Sofa.Simulation.init(root)

    ramp = Ramp(ramp_s)
    n_steps = int(round(duration_s / dt))
    v0 = tet_volumes(rest, tets)
    sign0 = np.sign(v0)
    frames, times, diag = [p0.astype(np.float32)], [0.0], []
    t_wall = time.time()
    status = "ok"
    for step in range(1, n_steps + 1):
        t = step * dt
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
             "inverted": inverted}
        diag.append(d)
        if step % record_every == 0 or step == n_steps:
            frames.append(x.astype(np.float32))
            times.append(t)
            log(f"[{label}] t={t:.2f}s load={s:.2f} max_disp={d['max_disp']:.1f}mm max_speed={d['max_speed']:.1f}mm/s inverted={inverted} ({time.time() - t_wall:.0f}s)")
        if inverted:
            status = f"{inverted} inverted tets at step {step}"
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
    # organs inside the wall: viscera-side slit nodes must stay on the gas side of the wall-side slit faces
    if "free_wall" in mesh and len(mesh["free_wall"]) and len(mesh.get("free_abdo", [])):
        from scipy.spatial import cKDTree

        fw = mesh["free_wall"]
        a, b, cc = x[fw[:, 0]], x[fw[:, 1]], x[fw[:, 2]]
        n = np.cross(b - a, cc - a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        cen = (a + b + cc) / 3
        an = np.unique(mesh["free_abdo"])
        d, j = cKDTree(cen).query(x[an])
        depth = -np.einsum("ij,ij->i", x[an] - cen[j], n[j])  # > 0: viscera node behind the wall-side face
        pen = np.maximum(depth, 0.0) * (d < 30.0)
        out["viscera_penetration_mm"] = {"max": float(pen.max()), "p99": float(np.percentile(pen, 99)),
                                         "n_over_2mm": int((pen > 2.0).sum())}
        if pen.max() > 10.0:
            out["flags"].append(f"viscera penetrate the wall by up to {pen.max():.0f} mm")
    return out
