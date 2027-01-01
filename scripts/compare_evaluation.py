"""Write the private sensitivity summary and a controlled Track A comparison."""
import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from insufflation.data import REPO_ROOT
from insufflation.evaluation import STRUCTURES, dense_cloud, valid_faces
from insufflation.ground_truth import extract
from insufflation.registration import apply
from scripts.baseline import handover_root
from scripts.evaluate import BASELINE, RUNS, load_surfaces

MAIN = RUNS[:3]


def comparison(folder, summary, handover):
    """Change one evaluation factor per row, retaining the archived geometry."""
    targets = load_surfaces(handover / "eval_final/gt_surfaces.npz")
    pre = load_surfaces(handover / "eval_final/pre_surfaces.npz")
    registration = json.loads((handover / "final_masks/registration.json").read_text())
    a_to_b = np.asarray(summary["registration"]) @ np.linalg.inv(registration["T_post_to_pre"])
    lo, hi = summary["pre_range_mm"]
    for key in ("scan_z_pre", "scan_z_post_in_pre"):
        lo = max(lo, registration[key][0] + 20)
        hi = min(hi, registration[key][1] - 20)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    sources = {}
    for run in (BASELINE, *MAIN):
        with np.load(folder / f"{run}.npz") as z:
            sources[run] = {n: (z[n+"_v"], z[n+"_f"], z[n+"_valid"]) for n in STRUCTURES}
    primary = summary["selection"]["primary"]
    results = {}
    with np.load(handover / "final_masks/post_eval.npz") as masks:
        for name, mask_name in zip(STRUCTURES, ("body", "cavity", "abdo")):
            v, f = targets[name]
            mesh = trimesh.Trimesh(v, f, process=False)
            sampled = trimesh.sample.sample_surface(mesh, int(mesh.area), seed=0)[0]
            a_cloud = np.vstack((v, sampled))
            a_tree = cKDTree(a_cloud[(a_cloud[:, 2] >= lo-30) & (a_cloud[:, 2] <= hi+30)])
            b_sample_a_mesh = dense_cloud(v, f, np.zeros(len(v), bool))
            b_sampling = cKDTree(b_sample_a_mesh[(b_sample_a_mesh[:, 2] >= lo-30) &
                                                  (b_sample_a_mesh[:, 2] <= hi+30)])
            b_roi = cKDTree(b_sample_a_mesh)
            b_reg = cKDTree(apply(a_to_b, b_sample_a_mesh))
            ev, ef, cap, _ = extract(masks[mask_name], masks["spacing"], masks["origin"],
                                      np.array(summary["registration"]))
            b_extract = cKDTree(dense_cloud(ev, ef, cap))
            results[name] = rows = {}
            for run, data in sources.items():
                sv, sf, ok = data[name]
                av, af = pre[name] if run == BASELINE else (sv, sf)
                if name == "skin":
                    m = trimesh.Trimesh(av, af, process=False)
                    components = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(af)))
                    av = av[np.unique(af[max(components, key=len)])]
                av = av[(av[:, 2] >= lo) & (av[:, 2] <= hi)]
                source_a_roi = sv[(sv[:, 2] >= lo) & (sv[:, 2] <= hi)]
                steps = (("track_a_replay", a_tree, av), ("sampling", b_sampling, av),
                         ("source_surface", b_sampling, source_a_roi),
                         ("evaluation_boundaries", b_roi, sv[ok]), ("registration", b_reg, sv[ok]),
                         ("extraction_and_scan_caps", b_extract, sv[ok]))
                row = {label: float(tree.query(p, workers=workers)[0].mean()) for label, tree, p in steps}
                row["track_b_primary"] = summary["results"][primary]["rigid"][run][name]["forward"]["mean"]
                rows[run] = row
    return results


def sensitivity(summary):
    result = {}
    primary = summary["selection"]["primary"]
    for name in STRUCTURES:
        cells = {}
        for mode, alignments in summary["results"].items():
            for alignment, arm in alignments.items():
                order = sorted(MAIN, key=lambda run: arm[run][name]["forward"]["mean"])
                cells[f"{mode}/{alignment}"] = {
                    "ranking": order,
                    "means_mm": {r: v[name]["forward"]["mean"] for r, v in arm.items()},
                    "improvement_mm": {r: v[name]["improvement_mm"] for r, v in arm.items()},
                }
        ref = cells[f"{primary}/rigid"]["means_mm"]
        for key, cell in cells.items():
            mode = key.split("/")[0]
            rigid = cells[f"{mode}/rigid"]["means_mm"]
            cell["delta_from_primary_rigid_mm"] = {r: v-ref[r] for r, v in cell["means_mm"].items()}
            cell["delta_from_same_candidate_rigid_mm"] = {r: v-rigid[r] for r, v in cell["means_mm"].items()}
        result[name] = dict(
            stable_ranking=len({tuple(c["ranking"]) for c in cells.values()}) == 1,
            cells=cells,
            consistently_beats_baseline={r: all(c["improvement_mm"][r] > 0 for c in cells.values()) for r in MAIN})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    root = REPO_ROOT / "outputs/track_b"
    folder = root / "evaluation" / args.case
    s = json.loads((folder / "metrics.json").read_text())
    handover = handover_root() / ("bano" + args.case[-2:])
    from scripts.validate_evaluation import validate
    mesh_checks = validate(args.case, root)
    ladder = comparison(folder, s, handover)
    sensitivity_data = sensitivity(s)
    result = dict(provisional=True, case=args.case, sensitivity=sensitivity_data, comparison=ladder, verified_mesh_qc=mesh_checks)
    out = root / "reports" / args.case
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    primary = s["selection"]["primary"]
    lines = [f"# Case {args.case[-2:]} — provisional Track B evaluation", "",
             f"Primary segmentation {primary}, estimated rigid registration. All distances in mm.", "",
             "| State | Skin mean | Inner wall mean | Viscera mean | Strict | Usable |",
             "|---|---:|---:|---:|---|---|"]
    for run, m in s["results"][primary]["rigid"].items():
        values = " | ".join(f"{m[n]['forward']['mean']:.2f}" for n in STRUCTURES)
        flags = " | ".join({True: "yes", False: "no", None: "—"}[s["sources"][run].get(k)]
                           for k in ("strict", "usable"))
        lines.append(f"| {run} | {values} | {flags} |")
    lines += ["", "## Sensitivity", ""]
    for name, m in sensitivity_data.items():
        cell_lines = []
        for config, cell in m["cells"].items():
            means = ", ".join(f"{r} {cell['means_mm'][r]:.2f}" for r in cell["ranking"])
            cell_lines.append(f"- {config} — {means}")
        stable = "stable" if m["stable_ranking"] else "changes"
        lines += [f"### {name.replace('_', ' ').capitalize()} ({stable})", "", *cell_lines, ""]
    lines += ["## Comparison with Track A", "",
              "Each row moves from the Track A replay through sampling, source extraction/component handling, boundaries, "
              "registration, and unsmoothed extraction with scan caps removed. The final step switches "
              "to the Track B target, so it includes segmentation, working grid and pelvic-cap policy. "
              "Effects are conditional on this order and can interact.", "",
              "| Structure | State | A replay | Sampling | Source | Boundaries | Registration | Target extraction | B primary |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in ladder.items():
        for run, row in rows.items():
            lines.append(f"| {name} | {run} | " + " | ".join(f"{v:.2f}" for v in row.values()) + " |")
    lines += ["", "The primary metric is Bano-style nearest cloud distance. The paper's anatomical "
              "support and sampling density are insufficiently specified for numerical benchmark equivalence.",
              "", "These measurements depend on a compartment proxy, provisional segmentation and "
              "registration, and inferred source cap locations. Geometry and simulation status are separate."]
    (out / "summary.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
