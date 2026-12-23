"""Where did a contact run fail? Labels, positions and contact distance of the inverted (or worst) tets and the nodes
inside the wall. Usage (sofa env): python scripts/bano_contact_diag.py <run> [<run> ...]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.contact_mesh import body_of, points_in_tets  # noqa: E402
from insufflation.sim.sofa_scene import penetration_depth, tet_volumes  # noqa: E402

NAMES = {1: "wall", 2: "diaphragm", 3: "abd. viscera", 4: "thorax"}
ROOT = Path("outputs/bano03")


def rng(p):
    return " ".join(f"{a}[{p[:, k].min():.0f},{p[:, k].max():.0f}]" for k, a in enumerate("xyz"))


for run in sys.argv[1:]:
    d = ROOT / "sim" / run
    f = d / "result.npz"
    z = np.load(f if f.exists() else d / "fail_state.npz")
    x = z["final"] if "final" in z.files else z["x"]
    rest = z["rest"] if "rest" in z.files else z["start"]
    mesh = json.loads((d / "checks.json").read_text())["mesh"]
    m = np.load(ROOT / "mesh" / f"{mesh}.npz")
    p, t, lab = m["points"], m["tets"], m["tet_label"]
    print(f"== {run} ({f.name if f.exists() else 'fail_state'})")
    fr = z["frames"]
    J = np.array([(tet_volumes(q.astype(float), t) / tet_volumes(rest, t)) for q in fr])
    print("  recorded frames: inverted", (J < 0).sum(1).tolist(), " min J", np.round(J.min(1), 2).tolist())
    r = tet_volumes(x, t) / tet_volumes(rest, t)
    fw, fa, aw = m["crack_free_wall"], m["crack_free_abdo"], m["crack_attached_wall"]
    on = np.isin(np.arange(len(p)), np.r_[fw.ravel(), fa.ravel()])
    for tag, sel in (("inverted", r < 0), ("J<0.3", r < 0.3)):
        i = np.nonzero(sel)[0]
        if len(i):
            c = p[t[i]].mean(1)
            print(f"  {tag}: {len(i)} tets", {NAMES[k]: int((lab[i] == k).sum()) for k in np.unique(lab[i])},
                  "CT position", rng(c), "| interface nodes per tet", np.bincount(on[t[i]].sum(1), minlength=5).tolist())
    sh = np.intersect1d(fa, fw)
    q = np.setdiff1d(np.unique(fa), sh)
    ins = points_in_tets(x, t[body_of(lab) == 0], x[q])
    dep = np.where(ins, np.abs(penetration_depth(x, np.vstack([fw, aw]), x[q])), 0)
    k = q[dep > 1.0]
    print(f"  viscera nodes inside wall: {int(ins.sum())}, max {dep.max():.2f} mm, > 1 mm: {len(k)}", rng(p[k]) if len(k) else "")
