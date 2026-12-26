"""nnInteractive runner for the Bano regions. Runs in its own env (~/envs/nnint), on a GPU node.

Model: nnInteractive (Isensee et al. 2025, https://github.com/MIC-DKFZ/nnInteractive). The weights are
licensed CC BY-NC-SA 4.0 (non-commercial use only).

Prompt file (JSON, voxel indices [i, j, k] of the full CT grid of that phase):
    {"objects": [{"name": "liver", "prompts": [
        {"type": "bbox",  "box": [[i1, i2], [j1, j2], [k, k + 1]], "positive": true, "why": "..."},
        {"type": "point", "ijk": [i, j, k], "positive": false, "why": "..."}]}]}
An object may have "init": "<phase>_<region>" (name of a mask in seg/): prompts then correct that mask.
Every object is segmented on its own (reset between objects); the region mask is the union of all objects.

Modes
    smoke                          print GPU info, run one 3D convolution
    run   --phase pre --regions a b   segment the regions from <prompts_dir>/<phase>_<region>.json
    serve --hours 3.5              keep the model loaded and process request files dropped into
                                   <out_dir>/nnint_queue/*.req (JSON {"phase":..., "region":...})

Output per region: <out_dir>/seg/<phase>_<region>.npz with
    mask   bool, cropped to the body box of the full CT grid
    offset (3,) crop start index;  work  bool mask on the work grid (share of voxels >= 0.5)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation.bano import load_config, load_ct_cache, load_work, out_dir, save_json  # noqa: E402


def smoke():
    import subprocess

    import torch

    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)
    x = torch.randn(1, 8, 128, 128, 128, device="cuda")
    conv = torch.nn.Conv3d(8, 16, 3, padding=1).cuda()
    t0 = time.time()
    y = conv(x)
    torch.cuda.synchronize()
    print("conv3d ok", tuple(y.shape), f"{time.time() - t0:.2f}s", flush=True)


class Runner:
    def __init__(self, cfg):
        import torch
        from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
        from nnInteractive.model_management import ensure_model_available, get_default_model_id

        self.cfg = cfg
        model_id = get_default_model_id()
        folder = ensure_model_available(model_id)
        print("model", model_id, folder, flush=True)
        self.session = nnInteractiveInferenceSession(
            device=torch.device("cuda"), use_torch_compile=False, verbose=False, torch_n_threads=4, do_autozoom=True
        )
        self.session.initialize_from_trained_model_folder(str(folder))
        self.phase = None

    def set_phase(self, phase: str):
        if phase == self.phase:
            return
        ct, grid = load_ct_cache(self.cfg, phase, mmap=True)
        work = load_work(self.cfg, phase)
        f = np.asarray(self.cfg["regions"]["work_factor"])
        idx = np.argwhere(work["body"])
        lo = np.maximum(idx.min(0) * f - 8, 0)
        hi = np.minimum((idx.max(0) + 1) * f + 8, np.array(ct.shape))
        self.offset, self.hi = lo, hi
        crop = np.ascontiguousarray(ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
        print(f"phase {phase}: crop {lo}..{hi} shape {crop.shape}", flush=True)
        self.session.set_image(crop[None])  # already x, y, z: no transpose, no normalisation
        self.target = np.zeros(crop.shape, np.uint8)
        self.session.set_target_buffer(self.target)
        self.full_shape = ct.shape
        self.work_shape = work["grid"].shape
        self.phase = phase

    def _local(self, ijk):
        return [int(round(v - o)) for v, o in zip(ijk, self.offset)]

    def segment(self, phase: str, region: str, prompt_file: Path) -> dict:
        self.set_phase(phase)
        spec = json.loads(prompt_file.read_text())
        union = np.zeros(self.target.shape, bool)
        hist = []
        for obj in spec["objects"]:
            self.session.reset_interactions()
            if obj.get("init"):  # start from an existing mask of the same phase, e.g. to correct one spot
                z = np.load(out_dir(self.cfg) / "seg" / f"{obj['init']}.npz")
                assert (z["offset"] == self.offset).all() and z["mask"].shape == self.target.shape, "crop differs"
                self.session.add_initial_seg_interaction(z["mask"].astype(np.uint8), run_prediction=False)
            for p in obj["prompts"]:
                t0 = time.time()
                if p["type"] == "point":
                    self.session.add_point_interaction(tuple(self._local(p["ijk"])), include_interaction=p["positive"])
                elif p["type"] == "bbox":
                    b = [[int(a) - int(o), int(c) - int(o)] for (a, c), o in zip(p["box"], self.offset)]
                    self.session.add_bbox_interaction(b, include_interaction=p["positive"])
                else:
                    raise ValueError(p["type"])
                print(f"  {phase}/{region} {obj['name']} {p['type']} {time.time() - t0:.0f}s", flush=True)
                hist.append({"object": obj["name"], "type": p["type"], "positive": p["positive"],
                             "voxels": int((self.target > 0).sum()), "s": round(time.time() - t0, 1)})
            union |= self.target > 0
        f = tuple(int(x) for x in self.cfg["regions"]["work_factor"])
        work = np.zeros(self.work_shape, np.float32)
        # share of foreground per work voxel (block mean); the crop starts at multiples of f only roughly,
        # so accumulate on the full grid index of each voxel
        idx = np.argwhere(union)
        gi = (idx + self.offset) // np.array(f)
        gi = gi[(gi < np.array(self.work_shape)).all(1)]
        np.add.at(work, tuple(gi.T), 1.0)
        work = work / float(np.prod(f)) >= 0.5
        out = out_dir(self.cfg) / "seg" / f"{phase}_{region}.npz"
        out.parent.mkdir(exist_ok=True)
        np.savez_compressed(out, mask=union, offset=self.offset, work=work, full_shape=np.array(self.full_shape))
        info = {"phase": phase, "region": region, "voxels": int(union.sum()), "history": hist,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompts": spec}
        with open(out_dir(self.cfg) / "seg" / "log.jsonl", "a") as fh:
            fh.write(json.dumps(info) + "\n")
        print(f"{phase}/{region}: {union.sum()} voxels", flush=True)
        return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "run", "serve"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase", default="pre")
    ap.add_argument("--regions", nargs="*", default=[])
    ap.add_argument("--hours", type=float, default=3.5)
    a = ap.parse_args()
    if a.mode == "smoke":
        smoke()
        return
    cfg = load_config(a.config)
    pdir = Path(cfg["out_dir"]) if False else (Path(__file__).resolve().parents[1] / cfg["regions"]["prompts_dir"])
    runner = Runner(cfg)
    if a.mode == "run":
        for r in a.regions:
            runner.segment(a.phase, r, pdir / f"{a.phase}_{r}.json")
        return
    q = out_dir(cfg) / "nnint_queue"
    q.mkdir(exist_ok=True)
    (q / "READY").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    end = time.time() + a.hours * 3600
    print("serving", q, flush=True)
    while time.time() < end:
        reqs = sorted(q.glob("*.req"))
        if not reqs:
            time.sleep(2)
            continue
        req = reqs[0]
        try:  # two servers may share one queue: whoever renames the file first gets the request
            r = json.loads(req.read_text())
            req.rename(req.with_suffix(".running"))
        except FileNotFoundError:
            continue
        try:
            info = runner.segment(r["phase"], r["region"], pdir / f"{r['phase']}_{r['region']}.json")
            save_json(req.with_suffix(".done"), {"ok": True, "voxels": info["voxels"], "history": info["history"]})
        except Exception as e:  # keep serving, report the error
            import traceback

            traceback.print_exc()
            save_json(req.with_suffix(".done"), {"ok": False, "error": repr(e)})
        req.with_suffix(".running").unlink(missing_ok=True)
    print("serve: time is up", flush=True)


if __name__ == "__main__":
    main()
