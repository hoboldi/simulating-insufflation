"""Cross-check completed evaluation caches and archived segmentation geometry."""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from insufflation.data import REPO_ROOT
from insufflation.evaluation import STRUCTURES, candidate, load_target, valid_faces
from insufflation.registration import apply


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def validate(case, root):
    folder = root / "evaluation" / case
    result = json.loads((folder / "metrics.json").read_text())
    source_files = {r: np.load(folder / f"{r}.npz") for r in result["sources"]}
    mesh_checks = {}
    try:
        for mode, alignments in result["results"].items():
            path, qc, _, _ = candidate(root, case, mode)
            origin = np.asarray(qc["grid"]["affine"])[:3, 3]
            step = np.diag(qc["grid"]["affine"])[:3] * qc["stride"]
            shape = np.ceil(np.asarray(qc["grid"]["shape"]) / qc["stride"]).astype(int)
            inverse = np.linalg.inv(qc["T_post_to_pre"])
            mesh_checks[mode] = {}
            with (np.load(path / "candidate_masks.npz") as masks,
                  np.load(path / "candidate_surfaces.npz") as surfaces,
                  np.load(path / "cut_vertices.npz") as cuts,
                  np.load(path / "pelvic_vertices.npz") as pelvic,
                  np.load(path / "preview_post.npz") as preview):
                verify(np.allclose(masks["origin"], origin) and np.allclose(masks["spacing"], step),
                       "Segmentation grid metadata mismatch")
                cavity, block, gas, skin = (masks[n] for n in ("inner_wall", "abdominal_viscera", "gas", "skin"))
                verify(not (np.any(block & gas) or np.any((block | gas) & ~cavity) or np.any(cavity & ~skin)),
                       "Segmentation mask containment failure")
                for name in (*STRUCTURES, "gas"):
                    mask = masks[name]
                    v, f, cut = surfaces[name+"_v"], surfaces[name+"_f"], cuts[name+"_cut_v"]
                    valid_faces(v, f, cut)
                    index = (apply(inverse, v)-origin)/step
                    eps = 1e-5
                    verify(np.all((index >= -.5-eps) & (index <= shape-.5+eps)),
                           f"{mode}/{name} lies outside the working grid")
                    np.testing.assert_array_equal(cut, ((index < -eps) | (index > shape-1+eps)).any(axis=1))
                    if name in ("inner_wall", "abdominal_viscera"):
                        k = qc["compartment"]["caudal_work_k"]
                        np.testing.assert_array_equal(pelvic[name+"_pelvic_v"], index[:, 2] <= k+.5+1e-5)
                    pv, pf = preview[name+"_v"], preview[name+"_f"]
                    valid_faces(pv, pf, np.zeros(len(pv), bool))
                    mesh = trimesh.Trimesh(v, f, process=False)
                    recorded = qc["qc"][name]
                    verify(mask.shape == tuple(shape) and mask.dtype == bool
                           and mask.sum() == recorded["voxels"] and len(v) == recorded["vertices"]
                           and len(f) == recorded["faces"] and mesh.area_faces.min() > 0
                           and mesh.is_watertight == recorded["watertight"]
                           and mesh.is_winding_consistent == recorded["winding_consistent"]
                           and cut[f].any(axis=1).sum() == recorded["cut_faces"],
                           f"Mesh or mask QC mismatch for {mode}/{name}")
                    mesh_checks[mode][name] = recorded
            for alignment, arm in alignments.items():
                with np.load(folder / f"errors-{mode}-{alignment}.npz") as maps:
                    for run, group in arm.items():
                        for name in STRUCTURES:
                            d = maps[f"{run}_{name}"]
                            ok = source_files[run][name+"_valid"]
                            np.testing.assert_array_equal(ok, np.isfinite(d))
                            forward = group[name]["forward"]
                            verify(ok.sum() == forward["n"], "Map size differs from metric count")
                            np.testing.assert_allclose(np.mean(d[ok], dtype=float), forward["mean"], rtol=1e-7)
        mode = result["selection"]["primary"]
        target, qc, _, _ = candidate(root, case, mode)
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
        cloud = load_target(target, "inner_wall", qc["T_post_to_pre"], "rigid")
        ok = source_files["sc_contact"]["inner_wall_valid"]
        vertices = source_files["sc_contact"]["inner_wall_v"][ok]
        with np.load(folder / f"errors-{mode}-rigid.npz") as maps:
            np.testing.assert_array_equal(
                cKDTree(cloud).query(vertices, workers=workers)[0].astype(np.float32),
                maps["sc_contact_inner_wall"][ok],
            )
    finally:
        for z in source_files.values():
            z.close()
    return mesh_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    root = REPO_ROOT / "outputs/track_b"
    mesh_checks = validate(args.case, root)
    report = root / "reports" / args.case
    report.mkdir(parents=True, exist_ok=True)
    (report / "validation.json").write_text(json.dumps(dict(
        case=args.case, provisional=True, mesh_checks=mesh_checks,
        cached_maps_checked=True, primary_contact_wall_repeat_exact_float32=True,
    ), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
