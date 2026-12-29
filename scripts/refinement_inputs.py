import json
import sys
import numpy as np
from insufflation.data import REPO_ROOT
from insufflation.refinement import prompts, anatomy, skin_cleanup, locate


def main():
    case, focus = sys.argv[1], int(sys.argv[2])
    root = REPO_ROOT / "outputs/track_b"
    run = root / "compartment" / case
    out = run / "refined"
    with np.load(run / "work.npz") as w:
        sp, stride, hu = w["spacing"], w["stride"], w["hu"]
    with np.load(out / "labels.npz") as z:
        labels = dict(z)
    with np.load(root / "ground_truth" / case / "nninteractive/candidate_masks.npz") as orig:
        visc, body = orig["abdominal_viscera"], orig["skin"]
        protected, bone, near = anatomy(labels, hu, sp)
        cleaned = skin_cleanup(body, protected | orig["inner_wall"] | labels["24"], sp)
    points = prompts(visc, labels, hu, sp, stride, focus)
    conflicts = {"wall": visc & labels["24"], "diaphragm": visc & labels["23"],
                 "spine": visc & bone, "paraspinal wall": visc & labels["24"] & near,
                 "skin protrusions": body & ~cleaned}
    audit = {k:locate(m, stride, sp) for k,m in conflicts.items()}
    (out/"plan.json").write_text(json.dumps(dict(focus=focus, points=points, audit=audit), indent=2))
    np.savez_compressed(out/"constraints.npz", original=visc, cleaned=cleaned,
                        protected=protected, bone=bone, near=near)
    if not points:
        raise ValueError("No reliable automatic prompt")


if __name__ == "__main__":
    main()
