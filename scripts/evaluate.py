"""Evaluate the frozen handover and the full Track B sensitivity matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from insufflation.data import REPO_ROOT
from insufflation.evaluation import (
    SEED, STRUCTURES, candidate, common_roi, dense_cloud, distances, target_mesh, valid_faces,
)
from insufflation.ground_truth import extract
from insufflation.registration import apply
from scripts.baseline import handover_root, limits, load_pre

RUNS = ("nw_tied", "sc_contact", "sc_contact_A", "sc_gravity")
BASELINE = "do_nothing"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_states(path):
    states = {}
    for line in path.read_text().splitlines():
        if line.startswith("| `"):
            name, strict, usable, penetration, reason = [x.strip() for x in line.strip("|").split("|")]
            if strict.lower() not in ("yes", "no") or usable.lower() not in ("yes", "no"):
                raise ValueError(f"Unrecognized status for {name}")
            states[name.strip('`')] = dict(strict=strict.lower() == "yes", usable=usable.lower() == "yes",
                                          penetration=penetration, reason=reason)
    if set(states) != set(RUNS):
        raise ValueError("Incomplete simulation status handover")
    return states


def load_surfaces(path):
    with np.load(path) as arrays:
        return {name: (arrays[name + "_v"], arrays[name + "_f"]) for name in STRUCTURES}


def referenced(vertices, faces):
    mask = np.zeros(len(vertices), bool)
    mask[np.unique(faces)] = True
    return mask


def source(vertices, faces, cut, roi):
    kept = valid_faces(vertices, faces, cut)
    ok = referenced(vertices, kept) & roi
    return vertices, faces, ok, cKDTree(dense_cloud(vertices, faces, cut))


def evaluate(case, root, handover, out, workers):
    policy_path = root / "protocol/selection.json"
    policy = json.loads(policy_path.read_text())[case]
    candidates = {mode: candidate(root, case, mode) for mode in policy["candidates"]}
    reg = next(iter(candidates.values()))[2]
    transform = np.asarray(reg["T_post_to_pre"])
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3))
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)):
        raise ValueError("Invalid proper rigid transform")
    inverse = np.linalg.inv(transform)
    pelvic = limits(root, case, policy)
    prefile = handover / "final_masks/pre_labels.npz"
    statefile = handover / "eval_final/states.md"
    lab, spacing, origin, interval = load_pre(prefile, reg)
    states = read_states(statefile)
    hashes = {str(p.relative_to(handover)): digest(p) for p in (prefile, statefile)}
    sources = {BASELINE: {}}
    info = {BASELINE: {"kind": "unchanged_pre_ct"}}

    for name in STRUCTURES:
        internal = name != "skin"
        if name != "abdominal_viscera":
            v, f, cut, _ = extract(lab == 3 if internal else lab > 0, spacing, origin, np.eye(4))
            if internal:
                cut |= v[:, 2] <= interval[0] + .5 * spacing[2] + 1e-6
            entry = source(v, f, cut, common_roi(v, reg, interval, pelvic, internal))
        sources[BASELINE][name] = entry
    work_hi = origin + spacing * (np.array(lab.shape) - 1)
    del lab

    for run in RUNS:
        folder = handover / "sim" / run
        final_path, start_path = (folder / f"surfaces_{stage}.npz" for stage in ("final", "start"))
        final = load_surfaces(final_path)
        start = load_surfaces(start_path) if start_path.exists() else {}
        for path in (final_path, start_path):
            if path.exists():
                hashes[str(path.relative_to(handover))] = digest(path)
        sources[run] = {}
        info[run] = dict(kind="gravity_diagnostic" if run == "sc_gravity" else "simulation_final",
                         **states[run])
        start_run = run + "_start"
        if start:
            sources[start_run] = {}
            info[start_run] = dict(kind="simulation_start", paired_final=run)
        for name, (v, f) in final.items():
            internal = name != "skin"
            v0, f0 = start.get(name, (v, f))
            if v0.shape != v.shape or not np.array_equal(f0, f):
                raise ValueError(f"Start/final topology differs for {run}/{name}")
            if ((v0 < origin - 2*spacing) | (v0 > work_hi + 2*spacing)).all(axis=0).any():
                raise ValueError(f"Source outside expected LPS mm grid for {run}/{name}")
            cut = ((v0 <= origin + spacing) | (v0 >= work_hi - spacing)).any(axis=1)
            if internal:
                cut |= v0[:, 2] <= interval[0] + spacing[2]
            roi = common_roi(v, reg, interval, pelvic, internal)
            if start:
                roi &= common_roi(v0, reg, interval, pelvic, internal)
                sources[start_run][name] = source(v0, f0, cut, roi)
            sources[run][name] = source(v, f, cut, roi)

    summary = dict(protocol="v1.1", case=case, provisional=True, selection=policy,
                   frame="pre CT LPS mm", seed=SEED, pre_range_mm=interval.tolist(),
                   pelvic_post_mm=float(pelvic), registration=transform.tolist(), sources=info,
                   handover_sha256=hashes, selection_sha256=digest(policy_path), results={})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        for run, meshes in sources.items():
            np.savez(staging / f"{run}.npz", **{
                name + suffix: a for name, (v, f, ok, _) in meshes.items()
                for suffix, a in (("_v", v), ("_f", f), ("_valid", ok))
            })
        for mode, (folder, qc, _, _) in candidates.items():
            summary["results"][mode] = arms = {a: {} for a in ("rigid", "identity")}
            summary.setdefault("candidate_sha256", {})[mode] = {
                name: digest(folder / name) for name in
                ("qc.json", "candidate_surfaces.npz", "cut_vertices.npz", "pelvic_vertices.npz")
            }
            maps = {alignment: {} for alignment in arms}
            for name in STRUCTURES:
                tv, tf, cut = target_mesh(folder, name)
                cloud = dense_cloud(tv, tf, cut)
                clean = valid_faces(tv, tf, cut)
                used = referenced(tv, clean)
                np.savez(staging / f"{mode}-{name}.npz", vertices=tv, faces=clean)
                for alignment, arm in arms.items():
                    points, verts = (cloud, tv) if alignment == "rigid" else (
                        apply(inverse, cloud), apply(inverse, tv))
                    tree = cKDTree(points)
                    roi = common_roi(verts, reg, interval, pelvic, name != "skin") & used
                    for run, meshes in sources.items():
                        v, _, ok, source_tree = meshes[name]
                        forward, errors, _ = distances(v, ok, tree, workers)
                        reverse, _, _ = distances(verts, roi, source_tree, workers)
                        baseline = forward["mean"] if run == BASELINE else arm[BASELINE][name]["forward"]["mean"]
                        improvement = baseline - forward["mean"]
                        arm.setdefault(run, {})[name] = dict(
                            forward=forward, reverse=reverse, symmetric_mean=(forward["mean"] + reverse["mean"])/2,
                            improvement_mm=improvement,
                            improvement_pct=100*improvement/baseline if baseline else None)
                        maps[alignment][f"{run}_{name}"] = errors.astype(np.float32)
            for alignment, arrays in maps.items():
                np.savez(staging / f"errors-{mode}-{alignment}.npz", **arrays)
        (staging / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = REPO_ROOT / "outputs/track_b"
    out = args.output or root / "evaluation" / args.case
    if out.exists():
        parser.error(f"Output already exists: {out}")
    evaluate(args.case, root, handover_root() / ("bano" + args.case[-2:]), out,
             int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))


if __name__ == "__main__":
    main()
