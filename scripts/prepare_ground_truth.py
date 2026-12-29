"""Build only independent candidates. All outputs live under Track B."""
import argparse
import json

import numpy as np
import trimesh

from insufflation.data import Case, REPO_ROOT
from insufflation.ground_truth import candidates, extract
from insufflation.registration import apply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    case = Case(parser.parse_args().case)
    root = REPO_ROOT / "outputs/track_b"
    snapshot = root / "registration" / case.case_id / "step5_start"
    reg = json.loads((snapshot / "registration.json").read_text())
    t = np.array(reg["T_post_to_pre"])
    ct = case.load_ct("post")
    grid = reg["grids"]["post"]
    if (reg["case"] != case.case_id or grid["series"] != ct.name or list(ct.data.shape) != grid["shape"]
            or not np.allclose(grid["affine"], ct.affine)):
        raise ValueError("Wrong registration for native post grid")
    masks, stride, stats = candidates(ct)
    spacing = stride * ct.spacing
    out = root / "ground_truth" / case.case_id
    out.mkdir(parents=True, exist_ok=True)
    report = dict(case=case.case_id, grid=grid, stride=stride.tolist(), T_post_to_pre=t.tolist(),
                  mask_frame="native post LPS mm", surface_frame="pre LPS mm", preview_frame="post LPS mm",
                  registration="step5_start, provisional", approved=False, rough_stats=stats,
                  parameters=dict(body_hu= -500, gas_hu= -900, smoothing=False, level=.5),
                  status=dict(inner_wall="missing", abdominal_viscera="missing", gas="missing"), qc={})
    export_masks(out, masks, report)


def export_masks(out, masks, report):
    surface, preview, cuts = {}, {}, {}
    t = np.array(report["T_post_to_pre"])
    affine = np.array(report["grid"]["affine"])
    stride = np.array(report["stride"])
    spacing, origin = np.diag(affine)[:3] * stride, affine[:3, 3]
    for name, mask in masks.items():
        print("Extracting", name, flush=True)
        v, f, cut, qc = extract(mask, spacing, origin, t)
        report["qc"][name] = qc
        report["status"][name] = "provisional"
        surface[name + "_v"], surface[name + "_f"] = v, f
        cuts[name + "_cut_v"] = cut
        mesh = trimesh.Trimesh(apply(np.linalg.inv(t), v), f, process=False)
        if len(f) > 120000:
            mesh = mesh.simplify_quadric_decimation(face_count=120000)
        preview[name + "_v"], preview[name + "_f"] = mesh.vertices, mesh.faces
    np.savez_compressed(out / "candidate_masks.npz", **masks, spacing=spacing, origin=origin, stride=stride)
    np.savez(out / "candidate_surfaces.npz", **surface)
    np.savez(out / "cut_vertices.npz", **cuts)
    np.savez(out / "preview_post.npz", **preview)
    (out / "qc.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Candidates ready for anatomical review", flush=True)


if __name__ == "__main__":
    main()
