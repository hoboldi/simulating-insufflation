"""Stage 3 driver (conda env `mesh`): region labels -> CGAL tetrahedral mesh + surfaces + checks.

    conda activate mesh
    python scripts/bano_mesh.py --variant tied --level coarse          # case
    python scripts/bano_mesh.py --variant tied --level coarse --synthetic   # synthetic torso (regression test)
Writes <out_dir>/mesh/<name>.npz and <name>.json (name = [synthetic_]<variant>_<level>).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import meshing as M  # noqa: E402
from insufflation.bano import load_config, out_dir, save_json, sub  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default="tied", choices=["tied", "separate"])
    ap.add_argument("--level", default="coarse")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    mp = cfg["mesh"][a.level]
    vox = float(mp["voxel_mm"])
    name = ("synthetic_" if a.synthetic else "") + f"{a.variant}_{a.level}"
    t0 = time.time()
    if a.synthetic:
        vol, origin = M.synthetic_torso(vox)
        zcut = (origin[2], origin[2] + (vol.shape[2] - 1) * vox)
    else:
        z = np.load(out_dir(cfg) / "regions" / "labels_pre.npz")
        lab, sp, org = z["labels"], z["spacing"], z["origin"]
        ka = np.nonzero((lab == M.ABDO).any((0, 1)))[0]
        z_lo = org[2] + ka.min() * sp[2] - cfg["mesh"].get("caudal_margin_mm", 30.0)
        z_hi = org[2] + (lab.shape[2] - 1) * sp[2]
        vol, origin = M.resample_labels(lab, sp, org, vox, (z_lo, z_hi))
        zcut = (origin[2], origin[2] + (vol.shape[2] - 1) * vox)
        # make the crop a closed body: everything at the crop planes stays wall (cavities do not reach them)
    vol = M.smooth_labels(vol, float(mp.get("label_sigma_vox", 0.0)))
    vol, n_removed = M.remove_skin_protrusions(vol, int(mp.get("skin_opening_vox", 0)))
    vol = M.make_slits(vol, a.variant)
    log = str(sub(cfg, "logs", f"cgal_{name}.log"))
    m = M.build_mesh(vol, origin, vox, mp, log, a.variant)
    s = M.surfaces(m, zcut)
    p, t, lab = m["points"], m["tets"], m["tet_label"]
    tv = M.tet_volumes(p, t)
    rep = {"name": name, "seconds": round(time.time() - t0, 1), "nodes": int(len(p)), "tets": int(len(t)),
           "flipped_fixed": m["n_flipped"], "crack": m["crack"],
           "skin_protrusion_voxels_removed": n_removed, "skin_protrusion_ml_removed": n_removed * vox ** 3 / 1000, "non_positive_tets": int((tv <= 1e-9).sum()), "zcut": zcut,
           "volume_check": {}, "boundary_components": m["components"],
           "surfaces": {k: int(len(v)) for k, v in s.items()}}
    for L, nm in M_NAMES.items():
        mesh_ml = float(tv[lab == L].sum()) / 1000
        mask_ml = float((vol == L).sum()) * vox ** 3 / 1000
        rep["volume_check"][nm] = {"mesh_ml": round(mesh_ml, 1), "mask_ml": round(mask_ml, 1),
                                   "rel_diff": round((mesh_ml - mask_ml) / max(mask_ml, 1e-9), 4),
                                   "nodes": int(len(np.unique(t[lab == L])))}
    # vertices shared between different boundary components (surfaces touching at single vertices)
    bf, comp = m["bnd_faces"], m["bnd_comp"]
    vc = {}
    for c in np.unique(comp):
        for v in np.unique(bf[comp == c]):
            vc.setdefault(int(v), set()).add(int(c))
    rep["shared_boundary_vertices"] = int(sum(len(x) > 1 for x in vc.values()))
    # mean edge length, min dihedral proxy
    e = np.linalg.norm(p[t[:, 1]] - p[t[:, 0]], axis=1)
    rep["edge_mm_median"] = float(np.median(e))
    q = tv / (np.maximum(e, 1e-9) ** 3)
    rep["quality_vol_over_edge3_p1"] = float(np.percentile(q, 1))
    flags = []
    for nm, v in rep["volume_check"].items():
        if v["mask_ml"] > 0 and abs(v["rel_diff"]) > 0.02:
            flags.append(f"volume {nm} off by {100 * v['rel_diff']:.1f} %")
    if rep["non_positive_tets"]:
        flags.append("degenerate tets")
    if rep["shared_boundary_vertices"]:
        flags.append(f"{rep['shared_boundary_vertices']} vertices shared between boundary components")
    rep["flags"] = flags
    np.savez_compressed(sub(cfg, "mesh", f"{name}.npz"), points=p, tets=t, tet_label=lab, zcut=np.array(zcut),
                        **{f"surf_{k}": v for k, v in s.items()},
                        **({f"crack_{k}": v for k, v in m["crack_faces"].items()} if m["crack_faces"] else {}))
    save_json(sub(cfg, "mesh", f"{name}.json"), rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "boundary_components"}, indent=1))
    print("boundary components:", [(c["faces"], [round(x) for x in c["bbox_size"]], c["owner_labels"]) for c in m["components"]])


M_NAMES = {1: "wall", 2: "diaphragm", 3: "abdominal_viscera", 4: "thoracic_viscera"}

if __name__ == "__main__":
    main()
