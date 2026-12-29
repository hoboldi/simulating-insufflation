"""Offline local inference. Adapted from Track A bano_nnint.py (0fe7b38)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def pool(mask, offset, stride, shape):
    """Block majority aligned with native CT indices, including crop offset."""
    before = offset % stride
    after = -(np.array(mask.shape) + before) % stride
    padded = np.pad(mask, list(zip(before, after)))
    dims = np.array(padded.shape) // stride
    blocks = padded.reshape(tuple(np.column_stack((dims, stride)).ravel()))
    out = np.zeros(shape, bool)
    out[tuple(slice(i, i+n) for i, n in zip(offset // stride, dims))] = (
        blocks.sum(axis=(1, 3, 5)) * 2 >= stride.prod())
    return out


def correction(pred, ref, spacing, stride, positive):
    """Point inside a large disagreement with the prior, never a user annotation."""
    diff = ref & ~pred if positive else pred & ~ref
    if not diff.any():
        return None
    d = ndi.distance_transform_edt(diff, sampling=spacing)
    if d.max() < 5:
        return None
    idx = np.array(np.unravel_index(d.argmax(), d.shape)) * stride
    return dict(type="point", ijk=idx.tolist(), positive=positive, source="automatic prior disagreement")


def main():
    import torch
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

    torch.manual_seed(413)
    root = Path("outputs/track_b")
    folder = root / "compartment" / sys.argv[1]
    info = json.loads((folder / "inputs.json").read_text())
    with np.load(folder / "work.npz") as w:
        ref, spacing, offset, stride = (w[k] for k in ("reference", "spacing", "offset", "stride"))
    crop = np.load(folder / "post_crop.npy").astype(np.float32)
    target = np.zeros(crop.shape, np.uint8)
    session = nnInteractiveInferenceSession(device=torch.device("cuda"), use_torch_compile=False,
                                           torch_n_threads=4, do_autozoom=True, enable_undo=False)
    session.initialize_from_trained_model_folder(str(root / "models/nnInteractive_v2.0"))
    session.set_image(crop[None])
    session.set_target_buffer(target)
    extra = folder / "human_points.json"
    points = json.loads(extra.read_text()) if extra.exists() else []
    history, masks = [], []
    for axis, prompt in enumerate(info["boxes"]):
        session.reset_interactions()
        bbox = np.array(prompt["box"]) - offset[:, None]
        if (bbox[:, 0] < 0).any() or (bbox[:, 1] > crop.shape).any():
            raise ValueError("Prompt outside crop")
        session.add_bbox_interaction(bbox.tolist(), include_interaction=True)
        log = [prompt]
        for positive in (False, True):
            p = correction(pool(target, offset, stride, ref.shape), ref, spacing, stride, positive)
            if p is not None:
                local = np.array(p["ijk"]) - offset
                if np.all((local >= 0) & (local < crop.shape)):
                    session.add_point_interaction(tuple(local.tolist()), include_interaction=positive)
                    log.append(p)
        for p in points:
            local = np.array(p["ijk"]) - offset
            if not np.all((local >= 0) & (local < crop.shape)):
                raise ValueError("Human point outside crop")
            session.add_point_interaction(tuple(local.tolist()), include_interaction=p["positive"])
            log.append(p)
        masks.append(pool(target, offset, stride, ref.shape))
        history.append(log)
        print("Completed view", axis, flush=True)
    np.savez_compressed(folder / "predictions.npz", votes=np.stack(masks))
    (folder / "prompts.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
