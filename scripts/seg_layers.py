"""Per-layer label diagnostics (labels only, no CT): what does each number in each layer look like?

Usage: python scripts/seg_layers.py 210914_animal_trial_03
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from insufflation import segmentation as S  # noqa: E402
from insufflation.data import Case  # noqa: E402

case = Case(sys.argv[1] if len(sys.argv) > 1 else "210914_animal_trial_03")
for ph, folder in S.find_exports(case).items():
    if folder is None:
        continue
    h = case.ct_header(ph)
    spacing = np.diag(np.asarray(h["space directions"], float))
    origin = np.asarray(h["space origin"], float)
    vox_ml = float(np.prod(spacing)) / 1000
    print(f"\n===== {ph}: {folder.name}  (LPS: +x links, +y posterior, +z kranial)", flush=True)
    layers = []
    for f in S._layer_files(folder):
        arr = (S._read_mhd(f) if f.suffix == ".mhd" else S._read_nii(f))[0]
        layers.append(arr)
        print(f"--- layer {f.name}", flush=True)
        print(f"{'#':>3} {'name':28} {'mL':>8} {'centroid x,y,z mm':>24} {'bbox x,y,z mm':>20} {'dicke mm':>8}", flush=True)
        for idx, sl in enumerate(ndimage.find_objects(arr), start=1):
            if sl is None:
                continue
            m = arr[sl] == idx
            n = int(m.sum())
            c = np.array(ndimage.center_of_mass(m)) + [s.start for s in sl]
            c = origin + c * spacing
            bb = np.array([s.stop - s.start for s in sl]) * spacing
            # boundary voxels (6-neighbourhood) -> mean thickness ~ 2 V / A
            border = n - int(ndimage.binary_erosion(m).sum())
            thick = 2 * n / max(border, 1) * float(np.mean(spacing))
            print(f"{idx:>3} {S.name(idx)[:28]:28} {n * vox_ml:8.1f} {np.array2string(c, precision=0, separator=','):>24} "
                  f"{np.array2string(bb, precision=0, separator=','):>20} {thick:8.1f}", flush=True)
    if len(layers) > 1:
        print("--- overlaps between layers (layerA:label x layerB:label -> mL)", flush=True)
        for a in range(len(layers)):
            for b in range(a + 1, len(layers)):
                both = (layers[a] > 0) & (layers[b] > 0)
                if not both.any():
                    continue
                code = layers[a][both].astype(np.int32) * 256 + layers[b][both]
                u, cnt = np.unique(code, return_counts=True)
                for uu, cc in sorted(zip(u, cnt), key=lambda t: -t[1])[:12]:
                    if cc * vox_ml < 1:
                        continue
                    la, lb = divmod(int(uu), 256)
                    print(f"  L{a}:{la} {S.name(la)[:18]:18} x L{b}:{lb} {S.name(lb)[:18]:18} {cc * vox_ml:8.1f} mL", flush=True)
