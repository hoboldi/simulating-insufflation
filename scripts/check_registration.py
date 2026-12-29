"""Secondary native CT contrast check. Never fit, update or select a transform here."""
import argparse
import json

import numpy as np
from scipy.ndimage import map_coordinates

from insufflation.data import Case, REPO_ROOT
from insufflation.registration import apply, sample


def contrast_check(pre, post, points, t):
    """Compare clipped intensities around skeletal edges on the same supported sites."""
    offsets = np.vstack((np.zeros(3), 2 * np.eye(3), -2 * np.eye(3)))
    p = (sample(points, 10000)[:, None] + offsets).reshape(-1, 3)
    a = pre.lps_to_index(p)
    b = post.lps_to_index(p)
    c = post.lps_to_index(apply(np.linalg.inv(t), p))
    ok = np.ones(len(a), dtype=bool)
    for indices, ct in ((a, pre), (b, post), (c, post)):
        ok &= np.all((indices >= 0) & (indices <= np.array(ct.data.shape) - 1), axis=1)
    if not ok.any():
        raise ValueError("No common coverage")

    def values(ct, idx):
        return np.clip(map_coordinates(ct.data, idx[ok].T, order=1, output=float), 100, 1200)

    ref = values(pre, a)
    out = {"samples": int(ok.sum())}
    for stage, idx in (("before", b), ("after", c)):
        other = values(post, idx)
        out[stage] = dict(correlation=float(np.corrcoef(ref, other)[0, 1]),
                          mae_hu=float(np.mean(np.abs(ref - other))))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    case = Case(parser.parse_args().case)
    folder = REPO_ROOT / "outputs/track_b/registration" / case.case_id
    report = json.loads((folder / "registration.json").read_text())
    t = np.array(report["T_post_to_pre"])
    pre, post = case.load_ct("pre"), case.load_ct("post")
    with np.load(folder / "selection.npz") as data:
        if not np.array_equal(t, data["T_post_to_pre"]):
            raise ValueError("Transform mismatch")
        scores = {name: contrast_check(pre, post, data["pre_" + name], t)
                  for name in ("spine", "pelvis")}
    lines = ["# Registration review", "", "Pending human review. Pelvic candidates excluded from ICP.",
             "", "## Post to pre LPS mm", "```", np.array2string(t, precision=9), "```",
             "", "|Region|Direction|State|Mean mm|Median mm|P95 mm|",
             "|---|---|---|---:|---:|---:|"]
    for name, stages in report["residuals_mm"].items():
        for stage, directions in stages.items():
            for direction, d in directions.items():
                lines.append(f"|{name}|{direction}|{stage}|{d['mean']:.4f}|{d['median']:.4f}|{d['p95']:.4f}|")
    lines += ["", "## Native CT check", "", "|Region|State|Correlation|Mean absolute HU error|",
              "|---|---|---:|---:|"]
    for name, stages in scores.items():
        for stage in ("before", "after"):
            s = stages[stage]
            lines.append(f"|{name}|{stage}|{s['correlation']:.5f}|{s['mae_hu']:.3f}|")
    lines += ["", "## ICP", ""]
    for level in report["fit"]["levels"]:
        lines.append(f"- Grid {level['grid_mm']} mm, {level['iterations']} iterations, "
                     f"last mean update {level['history'][-1]['update_mm']:.6f} mm, converged {level['converged']}")
    (folder / "contrast.json").write_text(json.dumps(dict(T_post_to_pre=t.tolist(), scores=scores),
                                                   indent=2, allow_nan=False) + "\n")
    (folder / "review.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
