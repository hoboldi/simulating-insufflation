"""Generate and audit a constrained refinement of the original Track B masks."""
import json
import sys
from insufflation.compartment import largest

import numpy as np
from scipy import ndimage as ndi

from insufflation.data import REPO_ROOT
from insufflation.refinement import constrain, locate
from scripts.prepare_ground_truth import export_masks


def audit(masks, labels, aux, sp, stride, focus):
    v = masks["abdominal_viscera"]
    regions = dict(wall=labels["24"], diaphragm=labels["23"], skeletal=aux["bone"],
                   posterior_wall=labels["24"] & aux["near"], right_kidney=labels["28"],
                   left_kidney=labels["29"], liver=labels["25"], spleen=labels["26"],
                   pancreas=labels["27"], rectum=labels["30"])
    k = int(round(focus/stride[2]))
    values, profiles = {}, {}
    for key, region in regions.items():
        overlap = region & v
        row = locate(overlap, stride, sp)
        row["label_pct"] = float(100*overlap.sum()/region.sum()) if region.any() else None
        row["focus_mm2"] = float(overlap[:, :, k].sum()*sp[0]*sp[1])
        values[key] = row
        profiles[key] = overlap.sum(axis=(0, 1))*sp[0]*sp[1]
    return values, profiles


def compare(out, old, new, pred, labels, aux, sp, stride, plan):
    focus = plan["focus"]
    rows = {}
    profiles = {}
    for phase, masks in [("original", old), ("model", {"abdominal_viscera":pred}), ("refined", new)]:
        rows[phase], per_slice = audit(masks, labels, aux, sp, stride, focus)
        profiles.update({phase+"_"+k:v for k,v in per_slice.items()})
    profiles["native_k"] = np.arange(pred.shape[2])*stride[2]
    np.savez(out/"profiles.npz", **profiles)
    lines = ["# Pig 03 candidate comparison", "",
             "Sampled manual labels and post spine candidates. Model = raw GPU update before constraints.",
             "Volumes are intersections in mL. Percentages use the entire sampled label as denominator.",
             "", "|Region|Original mL|Model mL|Refined mL|Original %|Refined %|Original slice mm²|Refined slice mm²|Refined peak i,j,k|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key in rows["original"]:
        a,b,c = (rows[phase][key] for phase in ("original","model","refined"))
        lines.append(f"|{key}|{a['ml']:.2f}|{b['ml']:.2f}|{c['ml']:.2f}|{a['label_pct']:.2f}|"
                     f"{c['label_pct']:.2f}|{a['focus_mm2']:.1f}|{c['focus_mm2']:.1f}|{c['peak']}|")
    lines += ["", f"Slice areas above use native k={focus}. Peak is a sampled overlap voxel in the largest axial section.",
              "For organs, overlap represents coverage. Wall and diaphragm overlap is a potential conflict.",
              "These are in-sample checks because labels also informed corrections.", "", "## Review sites", ""]
    sites = {}
    def site(name, m):
        if not m.any():
            return
        stats = locate(m, stride, sp)
        sites[name] = stats["peak"]
        lines.append(f"- {name} · {stats['peak']} · native k range {stats['native_k_range']} · {stats['ml']:.2f} mL")
    v = new["abdominal_viscera"]
    k = focus // stride[2]
    local = np.arange(v.shape[2]) == k
    site("Focus original", old["abdominal_viscera"] & (aux["bone"] | (labels["24"] & aux["near"])) & local)
    site("Focus residual", v & (aux["bone"] | (labels["24"] & aux["near"])) & local)
    site("Residual posterior wall", v & labels["24"] & aux["near"])
    site("Residual wall", v & labels["24"])
    site("Residual diaphragm", v & labels["23"])
    site("Residual bone", v & aux["bone"])
    site("Visceral change", old["abdominal_viscera"] & ~v)
    site("Right kidney missing", labels["28"] & ~v)
    site("Left kidney missing", labels["29"] & ~v)
    removed = old["skin"] & ~new["skin"]
    lab, count = ndi.label(removed, np.ones((3,3,3)))
    for i in range(1, count+1):
        site(f"Skin branch {i}", lab == i)
    rows["sites"] = sites
    rows["skin_removed_ml"] = float(removed.sum()*sp.prod()/1000)
    rows["focus"] = focus
    (out/"comparison.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    (out/"comparison.md").write_text("\n".join(lines)+"\n")
    (out/"label_checks.json").write_text(json.dumps({"24":{"inspect_native_ijk":rows["refined"]["wall"]["peak"]}}))


def main():
    case = sys.argv[1]
    base = REPO_ROOT / "outputs/track_b"
    run = base/"compartment"/case/"refined"
    root = base/"ground_truth"/case
    out = root/"refined"
    out.mkdir(exist_ok=True)
    plan = json.loads((run/"plan.json").read_text())
    original = root/"nninteractive"
    report = json.loads((original/"qc.json").read_text())
    with np.load(original/"candidate_masks.npz") as data:
        sp, stride = data["spacing"], data["stride"]
        old = {key:data[key] for key in ("skin","inner_wall","abdominal_viscera","gas")}
    with np.load(run/"labels.npz") as f, np.load(run/"constraints.npz") as g:
        labels, aux = dict(f), dict(g)
    with np.load(run.parent/"work.npz") as f, np.load(run/"prediction.npz") as g:
        hu, pred = f["hu"], g["mask"]
    if not np.array_equal(old["abdominal_viscera"], aux["original"]):
        raise ValueError("Initial mask changed")
    v = constrain(aux["original"], pred, labels, aux["protected"], aux["bone"], aux["near"], hu, sp)
    # Keep free gas fixed so a retracted wall voxel cannot be misreported as gas.
    cavity = largest(old["inner_wall"] & ~(aux["original"] & ~v))
    new = dict(skin=aux["cleaned"], abdominal_viscera=v, inner_wall=cavity, gas=old["gas"])
    if (np.any((v | new["gas"]) & ~cavity) or np.any(cavity & ~new["skin"])
            or np.any(v & new["gas"]) or ndi.label(cavity)[1] != 1):
        raise ValueError("Invalid nested masks")
    compare(out, old, new, pred, labels, aux, sp, stride, plan)
    k = report["compartment"]["caudal_work_k"]
    report.update(mode="refined", source="Track B nnInteractive update · manual label and CT constraints · original annotation-guided initialization",
                  refinement=plan, qc={}, compartment=dict(caudal_work_k=k, gas="unchanged from original"))
    export_masks(out, new, report)
    t = np.linalg.inv(report["T_post_to_pre"])
    with np.load(out/"candidate_surfaces.npz") as s:
        np.savez(out/"pelvic_vertices.npz", **{name+"_pelvic_v": s[name+"_v"]@t[2,:3]+t[2,3]
                 <= report["grid"]["affine"][2][3]+(k+.5)*sp[2]+1e-6 for name in ("inner_wall","abdominal_viscera")})


if __name__ == "__main__":
    main()
