"""Offline updates to a saved Track B initial segmentation, with no reference input."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.predict_compartment import pool


def main():
    import torch
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    torch.manual_seed(413)
    root = Path("outputs/track_b")
    run = root / "compartment" / sys.argv[1]
    out = run / "refined"
    points = json.loads((out / "plan.json").read_text())["points"]
    with np.load(run / "work.npz") as w:
        offset, stride = w["offset"], w["stride"]
    with np.load(out / "constraints.npz") as z:
        initial = z["original"]
    crop = np.load(run / "post_crop.npy").astype(np.float32)
    index = [(np.arange(n)+o)//s for n,o,s in zip(crop.shape, offset, stride)]
    native = initial[np.ix_(*index)].astype(np.uint8)
    target = np.zeros_like(native)
    session = nnInteractiveInferenceSession(device=torch.device("cuda"), use_torch_compile=False,
                                           torch_n_threads=4, do_autozoom=True, enable_undo=False)
    session.initialize_from_trained_model_folder(str(root / "models/nnInteractive_v2.0"))
    session.set_image(crop[None])
    session.set_target_buffer(target)
    session.add_initial_seg_interaction(native, run_prediction=False)
    for i, point in enumerate(points):
        local = np.array(point["ijk"]) - offset
        if not np.all((local >= 0) & (local < crop.shape)):
            raise ValueError("Point outside crop")
        session.add_point_interaction(tuple(local.tolist()), include_interaction=point["positive"])
        print("Completed correction", i+1, flush=True)
    mask = pool(target, offset, stride, initial.shape)
    if not mask.any():
        raise ValueError("Empty prediction")
    np.savez_compressed(out / "prediction.npz", mask=mask)


if __name__ == "__main__":
    main()
