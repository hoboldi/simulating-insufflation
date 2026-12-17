"""Manual organ segmentations from `atlas/Organe für Christian/` (ImFusion Labels exports).

Not described in the dataset README. What we found (2026-12-17, see CLAUDE.local.md):
- one folder per scan, `MMDDYYYY Organe M` = mit Kapno (post), `... O` = ohne Kapno (pre);
  some are named differently (`Export M 30112021 1`, `101221/...`), so we do NOT match by name
  but by grid: a label export belongs to a CT when size and origin are identical.
- per folder `N.*` (copy of the CT) and `N-labels.*` (uint8 labelmap); N = 0, 1, 2, (3) are
  separate label *layers* of the same scan (structures may overlap between layers).
- label names are only stored in the ImFusion project files (`Noch nicht exportiert/*/project.xml`),
  not in the exports. LABELS below is copied from those; numbering may differ per export
  (assumption to verify per case, see `analyze`).
"""

from __future__ import annotations

import os
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage import measure

from .data import ATLAS_ROOT, Case, CTVolume, Phase

ORGAN_ROOT = ATLAS_ROOT / "Organe für Christian"

# index: (name, colour) from `Noch nicht exportiert/240821 ohne Kapno/project.xml`
LABELS: dict[int, tuple[str, tuple[int, int, int]]] = {
    1: ("Truncus coeliacus", (229, 57, 52)),
    2: ("Arteria hepatica", (0, 153, 193)),
    3: ("Arteria lienalis", (253, 216, 52)),
    4: ("Arteria gastrica sinistra", (67, 160, 71)),
    5: ("Aorta", (156, 38, 176)),
    6: ("Arteria mesenterica superior", (251, 140, 0)),
    7: ("Arteria mesenterica inferior", (244, 143, 177)),
    8: ("Arteria renalis rechts", (29, 136, 229)),
    9: ("Arteria renalis links", (230, 238, 156)),
    10: ("Arteria iliaca rechts", (63, 81, 181)),
    11: ("Arteria iliaca links", (255, 213, 79)),
    12: ("Vena cava", (0, 128, 136)),
    13: ("Vena portae", (230, 161, 23)),
    14: ("Vena hepatica", (161, 230, 23)),
    15: ("Vena splenica", (23, 230, 23)),
    16: ("Vena mesenterica superior", (23, 230, 161)),
    17: ("Vena mesenterica inferior", (23, 161, 230)),
    18: ("Vena renalis rechts", (23, 23, 230)),
    19: ("Vena renalis links", (161, 23, 230)),
    20: ("Vena iliaca rechts", (230, 23, 161)),
    21: ("Vena iliaca links", (230, 138, 138)),
    22: ("Ösophagus", (230, 199, 138)),
    23: ("Diaphragma", (199, 230, 138)),
    24: ("Bauchdecke", (138, 230, 138)),
    25: ("Leber", (138, 230, 199)),
    26: ("Milz", (138, 199, 230)),
    27: ("Pankreas", (138, 138, 230)),
    28: ("Niere rechts", (199, 138, 230)),
    29: ("Niere links", (230, 138, 199)),
    30: ("Rektum", (230, 27, 23)),
    31: ("Tumor / Label 31", (230, 166, 23)),
    32: ("Ureter re / Label 32", (156, 230, 23)),
    33: ("Ureter li / Label 33", (23, 230, 27)),
    34: ("Label 34", (23, 230, 166)),
    # our own virtual labels for collective labels found in extra layers (see FIXES)
    40: ("Arterien gesamt (Sammel-Label)", (200, 60, 60)),
    41: ("Venen gesamt (Sammel-Label)", (60, 90, 200)),
    42: ("Leber-Variante Ebene 0 (zu groß)", (90, 160, 140)),
}
GROUPS = {
    "Arterien": range(1, 12),
    "Venen": range(12, 22),
    "Organe": [22, 25, 26, 27, 28, 29, 30],
    "Bauchwand / Zwerchfell": [23, 24],
    "Sonstige": [31, 32, 33, 34],
    "Sammel-Labels / Varianten": [40, 41, 42],
}
SOLID = [25, 26, 27, 28, 29]  # should keep their volume between pre and post
LUT = np.zeros((256, 4), np.uint8)
for _i, (_n, _c) in LABELS.items():
    LUT[_i] = (*_c, 200)
LUT[35:40] = (255, 255, 255, 200)  # unknown values show up white
LUT[43:] = (255, 255, 255, 200)


def name(i: int) -> str:
    return LABELS.get(i, (f"Label {i}", None))[0]


# Per (case, phase): {layer: {number in file: number we use}}. OUR INTERPRETATION from
# scripts/seg_layers.py (volume, position, thickness compared with the other phase), not
# confirmed by the annotator. Shown in the viewer's Segmentierung tab.
FIXES: dict[tuple[str, str], dict[int, dict[int, int]]] = {
    ("210914_animal_trial_03", "pre"): {
        # 22: thin dome at the top of the abdomen, 48 mL, like post Diaphragma (79 mL)
        # 23: 4.35 L shell on the anterior side, like post Bauchdecke (7.65 L)
        # 24: 3.7 mL tube near the cardia, like post Ösophagus (6.2 mL)
        0: {22: 23, 23: 24, 24: 22, 25: 42},  # 25 here = 2.9 L, post liver 1.46 L, layer 2 liver 1.49 L
        2: {5: 40, 12: 41},  # whole arterial tree / 832 mL thin venous structure over all organs
    },
    ("210914_animal_trial_03", "post"): {
        1: {5: 40, 12: 41},  # arterial tree (contains all layer-0 arteries) / venous tree
    },
}
FIX_NOTES: dict[str, list[str]] = {
    "210914_animal_trial_03": [
        "**pre, Ebene 0: Nummern 22/23/24 vertauscht.** Die Struktur unter 22 ist eine dünne Kuppel oben im "
        "Bauch (48 mL, ~2–5 mm dick) wie das Post-Diaphragma, 23 ist eine große Schale vorne (4,35 L) wie die "
        "Post-Bauchdecke, 24 ist ein kleiner Schlauch am Mageneingang (3,7 mL) wie der Post-Ösophagus. "
        "Umbenannt zu 23 Diaphragma, 24 Bauchdecke, 22 Ösophagus.",
        "**pre, Ebene 0, Label 25 (2,9 L)** ist doppelt so groß wie die Leber in Ebene 2 (1,49 L) und post (1,46 L) "
        "und enthält diese fast ganz → als Variante 42 geführt, Leber = Ebene 2.",
        "**Sammel-Labels:** Ebene 2 (pre) bzw. 1 (post) enthalten unter 5 den ganzen Arterienbaum und unter 12 "
        "eine Venen-Struktur über alle Organe (pre 832 mL, ~2 mm dünn, vermutlich übersegmentiert) → 40 / 41.",
    ],
}


# ---------------------------------------------------------------- reading


def _read_mhd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ImFusion MetaImage -> (array [i,j,k] in LPS order, origin LPS mm, spacing)."""
    hdr = dict(
        (k.strip(), v.strip()) for k, v in (l.split("=", 1) for l in path.read_text().splitlines() if "=" in l)
    )
    dims = [int(x) for x in hdr["DimSize"].split()]
    orient = np.array([float(x) for x in hdr["Orientation"].split()]).reshape(3, 3)
    if not np.allclose(np.abs(orient), np.eye(3)) or not np.allclose(orient, np.eye(3)):
        raise NotImplementedError(f"orientation {orient.ravel()} in {path}")
    dtype = {"MET_UCHAR": np.uint8, "MET_SHORT": np.int16, "MET_USHORT": np.uint16}[hdr["ElementType"]]
    raw = (path.parent / hdr["ElementDataFile"]).read_bytes()
    if hdr.get("CompressedData", "False") == "True":
        raw = zlib.decompress(raw)
    arr = np.frombuffer(raw, dtype).reshape(dims[::-1]).transpose(2, 1, 0)  # file is x fastest
    origin = np.array([float(x) for x in hdr["Position"].split()])
    spacing = np.array([float(x) for x in hdr["ElementSpacing"].split()])
    return arr, origin, spacing


def _nii_grid(img) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """origin (LPS mm of voxel 0 after flips), spacing, axes to flip so index order = +L,+P,+S."""
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ img.affine
    m = lps[:3, :3]
    if not np.allclose(m, np.diag(np.diag(m)), atol=1e-4):
        raise NotImplementedError("non axis-aligned NIfTI")
    d = np.diag(m)
    flips = [a for a in range(3) if d[a] < 0]
    origin = lps[:3, 3].copy()
    for a in flips:
        origin[a] += d[a] * (img.shape[a] - 1)
    return origin, np.abs(d), flips


def _read_nii(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    origin, spacing, flips = _nii_grid(img)
    arr = np.asanyarray(img.dataobj)
    for a in flips:
        arr = np.flip(arr, axis=a)
    return np.ascontiguousarray(arr), origin, spacing


def _grid_only(path: Path) -> tuple[tuple[int, ...], np.ndarray]:
    if path.suffix == ".mhd":
        hdr = dict((k.strip(), v.strip()) for k, v in (l.split("=", 1) for l in path.read_text().splitlines() if "=" in l))
        return tuple(int(x) for x in hdr["DimSize"].split()), np.array([float(x) for x in hdr["Position"].split()])
    img = nib.load(str(path))
    origin, _, _ = _nii_grid(img)
    return tuple(int(x) for x in img.shape[:3]), origin


def _layer_files(folder: Path) -> list[Path]:
    """One file per layer N, preferring .mhd (ImFusion-native) over .nii.gz over .nii."""
    out = []
    for n in sorted({int(m.group(1)) for p in folder.iterdir() if (m := re.match(r"(\d+)-labels\.", p.name))}):
        for ext in (".mhd", ".nii.gz", ".nii"):
            p = folder / f"{n}-labels{ext}"
            if p.is_file():
                out.append(p)
                break
    return out


def _ct_copy_file(label_file: Path) -> Path | None:
    n = label_file.name.split("-labels")[0]
    for ext in (".mhd", ".nii.gz", ".nii"):
        p = label_file.parent / f"{n}{ext}"
        if p.is_file():
            return p
    return None


def label_folders() -> list[Path]:
    return sorted({p.parent for p in ORGAN_ROOT.rglob("*-labels.*")})


def find_exports(case: Case, tol_mm: float = 0.6) -> dict[Phase, Path | None]:
    """Label folder per phase, matched by CT grid (size + origin), not by folder name."""
    refs = {}
    for ph in ("pre", "post"):
        h = case.ct_header(ph)
        refs[ph] = (tuple(int(x) for x in h["sizes"]), np.asarray(h["space origin"], float))
    found: dict[Phase, Path | None] = {"pre": None, "post": None}
    for folder in label_folders():
        files = _layer_files(folder)
        if not files:
            continue
        try:
            shape, origin = _grid_only(files[0])
        except Exception:
            continue
        for ph, (rshape, rorigin) in refs.items():
            if shape == rshape and np.all(np.abs(origin - rorigin) < tol_mm):
                found[ph] = folder
    return found


# ---------------------------------------------------------------- loading


@dataclass
class Segmentation:
    folder: Path
    files: list[Path]
    layers: list[np.ndarray]  # uint8 [i, j, k] on the CT grid, one per export layer
    combined: np.ndarray  # later layers drawn on top (display only)
    origin_offset_mm: float
    objects: list[list] = field(default_factory=list)  # ndimage.find_objects per layer


def load(folder: Path, ct: CTVolume, fixes: dict[int, dict[int, int]] | None = None) -> Segmentation:
    files = _layer_files(folder)
    layers, offs = [], []
    for li, f in enumerate(files):
        arr, origin, spacing = _read_mhd(f) if f.suffix == ".mhd" else _read_nii(f)
        if arr.shape != ct.data.shape:
            raise ValueError(f"{f}: shape {arr.shape} != CT {ct.data.shape}")
        if not np.allclose(spacing, ct.spacing, atol=1e-3):
            raise ValueError(f"{f}: spacing {spacing} != CT {ct.spacing}")
        offs.append(float(np.max(np.abs(origin - ct.origin))))
        arr = arr.astype(np.uint8, copy=False)
        if fixes and li in fixes:
            lut = np.arange(256, dtype=np.uint8)
            for old, new in fixes[li].items():
                lut[old] = new
            arr = lut[arr]
        layers.append(arr)
    combined = layers[0].copy()
    for L in layers[1:]:
        np.copyto(combined, L, where=L > 0)
    objects = [ndimage.find_objects(L) for L in layers]
    return Segmentation(folder, files, layers, combined, max(offs), objects)


def ct_copy_check(seg: Segmentation, ct: CTVolume, step: int = 8) -> dict:
    """Compare the CT copy stored next to the labels with our ATLAS CT on a sparse grid.
    Equal voxels (up to a constant offset) prove the labels sit on the same voxel indices
    (no flipped axis, no shift)."""
    p = _ct_copy_file(seg.files[0])
    if p is None:
        return {"ok": None, "text": "keine CT-Kopie neben den Labels"}
    arr, _, _ = _read_mhd(p) if p.suffix == ".mhd" else _read_nii(p)
    a = arr[::step, ::step, ::step].astype(np.float32)
    b = ct.data[::step, ::step, ::step].astype(np.float32)
    valid = (b > -1000) & (b < 2000)
    diff = a[valid] - b[valid]
    off = float(np.median(diff))
    exact = float(np.mean(np.abs(diff - off) < 1.5))
    corr = float(np.corrcoef(a[valid], b[valid])[0, 1])
    # same test against the CT flipped along P (ImFusion exports with yIsDownwards=1)
    bf = ct.data[:, ::-1, :][::step, ::step, ::step].astype(np.float32)
    corr_flip = float(np.corrcoef(a.ravel(), bf.ravel())[0, 1])
    ok = corr > 0.95 and corr - corr_flip > 0.3
    return {
        "ok": ok,
        "file": p.name,
        "offset_hu": off,
        "exact_fraction": exact,
        "corr": corr,
        "corr_flipped": corr_flip,
        "text": f"CT-Kopie `{p.name}` vs. ATLAS-CT (jeder {step}. Voxel): Korrelation {corr:.3f}, "
        f"gegen P-gespiegelt nur {corr_flip:.3f} -> {'gleiche Geometrie' if ok else 'Geometrie fraglich'}; "
        f"Werte nicht bitgleich ({exact:.0%} exakt, Median-Offset {off:+.0f} HU)",
    }


# ---------------------------------------------------------------- analysis


def analyze(seg: Segmentation, ct: CTVolume) -> dict[int, dict]:
    """Per label (union over layers): size, layers, HU, fragmentation, slice gaps, centroid (LPS mm)."""
    vox_ml = float(np.prod(ct.spacing)) / 1000.0
    where: dict[int, list[tuple[int, tuple]]] = {}
    for li, objs in enumerate(seg.objects):
        for idx, sl in enumerate(objs, start=1):
            if sl is not None:
                where.setdefault(idx, []).append((li, sl))
    out = {}
    for idx, items in sorted(where.items()):
        box = tuple(slice(min(sl[a].start for _, sl in items), max(sl[a].stop for _, sl in items)) for a in range(3))
        m = np.zeros(tuple(x.stop - x.start for x in box), bool)
        for li, _ in items:
            m |= seg.layers[li][box] == idx
        n = int(m.sum())
        hu = ct.data[box][m]
        lab, ncomp = ndimage.label(m, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())[1:]
        zs = np.nonzero(m.any(axis=(0, 1)))[0]
        k_span = int(zs.max() - zs.min() + 1)
        border = n - int(ndimage.binary_erosion(m).sum())
        cen_idx = np.array(ndimage.center_of_mass(m)) + [x.start for x in box]
        out[idx] = dict(
            name=name(idx), voxels=n, volume_ml=n * vox_ml, layers=[li for li, _ in items],
            hu_median=float(np.median(hu)), hu_p10=float(np.percentile(hu, 10)), hu_p90=float(np.percentile(hu, 90)),
            ncomp=int(ncomp), largest=float(sizes.max() / n), k_cov=len(zs) / k_span, k_span_mm=k_span * ct.spacing[2],
            thickness_mm=2 * n / max(border, 1) * float(np.mean(ct.spacing)),
            centroid=ct.index_to_lps(cen_idx), bbox_mm=np.array([x.stop - x.start for x in box]) * ct.spacing,
        )
    return out


def overlap_voxels(seg: Segmentation) -> int:
    if len(seg.layers) < 2:
        return 0
    cnt = np.zeros(seg.layers[0].shape, np.uint8)
    for L in seg.layers:
        cnt += L > 0
    return int((cnt > 1).sum())


def body_midline_x(ct: CTVolume) -> float:
    v = ct.data[::4, ::4, ::4] > -500
    xs = np.nonzero(v)[0]
    return float(ct.origin[0] + xs.mean() * 4 * ct.spacing[0])


def quality_flags(st_pre: dict[int, dict] | None, st_post: dict[int, dict] | None, midline: dict[Phase, float]) -> dict[int, list[str]]:
    """Rule-based remarks per label (own heuristics, thresholds are assumptions)."""
    flags: dict[int, list[str]] = {}
    for ph, st in (("pre", st_pre), ("post", st_post)):
        if not st:
            continue
        for i, s in st.items():
            f = flags.setdefault(i, [])
            if s["volume_ml"] < 0.5:
                f.append(f"{ph}: winzig ({s['volume_ml']:.2f} mL)")
            if s["k_cov"] < 0.9 and s["volume_ml"] > 0.5:
                f.append(f"{ph}: Lücken, nur {s['k_cov']:.0%} der Axialschichten im Bereich belegt")
            if s["largest"] < 0.8 and s["ncomp"] > 1:
                f.append(f"{ph}: zerstückelt ({s['ncomp']} Teile, größtes {s['largest']:.0%})")
            nm = s["name"].lower()
            side = "right" if re.search(r"rechts|\bre\b", nm) else "left" if re.search(r"links|\bli\b", nm) else None
            if side:
                # LPS: +x = patient left
                is_left = s["centroid"][0] > midline[ph]
                if (side == "left") != is_left:
                    f.append(f"{ph}: Seite passt nicht zum Namen (Schwerpunkt {'links' if is_left else 'rechts'} der Mitte)")
    if st_pre and st_post:
        for i in set(st_pre) | set(st_post):
            f = flags.setdefault(i, [])
            if i not in st_pre:
                f.append("nur post")
                continue
            if i not in st_post:
                f.append("nur pre")
                continue
            r = st_post[i]["volume_ml"] / max(st_pre[i]["volume_ml"], 1e-6)
            if i in SOLID and not 0.8 < r < 1.25:
                f.append(f"Volumen post/pre = {r:.2f} (festes Organ, sollte ≈ 1 sein)")
            if not 0.33 < r < 3:
                # maybe the number means something else in the other export: look for a match
                v = st_pre[i]["volume_ml"]
                cands = [j for j, s in st_post.items() if j != i and 0.7 < s["volume_ml"] / max(v, 1e-6) < 1.4]
                hint = f"; pre-Volumen passt eher zu post-Label {', '.join(f'{j} {name(j)}' for j in cands)}" if cands else ""
                f.append(f"Volumen post/pre = {r:.2f}, stark verschieden{hint}")
    return flags


# ---------------------------------------------------------------- meshes


def label_mesh(seg: Segmentation, ct: CTVolume, idx: int, factor: int = 2, max_faces: int = 40_000):
    """Surface of one label (union over layers), in LPS metres. None if too small."""
    import trimesh

    best = None
    for sl in seg.objects:
        if len(sl) >= idx and sl[idx - 1] is not None:
            s = sl[idx - 1]
            best = s if best is None else tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(best, s))
    if best is None:
        return None
    m = np.zeros(tuple(x.stop - x.start for x in best), bool)
    for L in seg.layers:
        m |= L[best] == idx
    m = m[::factor, ::factor, ::factor]
    if m.sum() < 8:
        return None
    m = np.pad(m, 1)
    verts, faces, _, _ = measure.marching_cubes(m.astype(np.float32), 0.5, spacing=tuple(ct.spacing * factor))
    verts = verts - ct.spacing * factor + ct.origin + np.array([x.start for x in best]) * ct.spacing
    mesh = trimesh.Trimesh(verts, faces, process=False)
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    return np.asarray(mesh.vertices) * 0.001, np.asarray(mesh.faces)


# ---------------------------------------------------------------- report


def _fmt_flags(f: list[str]) -> str:
    return "; ".join(f) if f else "–"


def report_markdown(case_id: str, exports: dict, segs: dict, stats: dict, checks: dict, overlaps: dict,
                    flags: dict[int, list[str]]) -> str:
    """Explanation for the viewer tab: source, classes, abdominal wall / diaphragm, quality."""
    lines = [f"#### Segmentierung · {case_id}"]
    if not any(exports.values()):
        lines += [
            "**Für diesen Fall gibt es keine Organsegmentierung.** Geprüft über alle Label-Exporte in "
            "`atlas/Organe für Christian/` (Gittergröße + Ursprung müssen zum CT passen). "
            "Der Ordner `Noch nicht exportiert/Schwein 10 - 111621` ist leer. Im Viewer gibt es hier nur "
            "die groben Schwellwert-Regionen."
        ]
        return "\n".join(lines)
    lines += [
        "**Quelle:** manuelle Segmentierung (ImFusion Labels, Kürzel „BM“, Doktorarbeit), "
        "nicht im README beschrieben. Zuordnung zum CT über identisches Gitter, nicht über den Ordnernamen.",
        "",
        "| | Export-Ordner | Ebenen | Gitter | passt CT-Kopie? | Überlappung zw. Ebenen |",
        "|---|---|---|---|---|---|",
    ]
    for ph in ("pre", "post"):
        f = exports.get(ph)
        if f is None:
            lines.append(f"| {ph} | – | | | | |")
            continue
        s, c = segs[ph], checks[ph]
        ok = "ja, gleiche Geometrie" if c.get("ok") else ("nicht geprüft" if c.get("ok") is None else "**nein**")
        lines.append(
            f"| {ph} | `{f.name}` | {len(s.layers)} | Ursprung ±{s.origin_offset_mm:.2f} mm | "
            f"{ok} (r={c.get('corr', float('nan')):.3f}, gespiegelt {c.get('corr_flipped', float('nan')):.2f}) | "
            f"{overlaps[ph]:,} Voxel |"
        )
    present = sorted(set().union(*[set(st) for st in stats.values() if st]))
    lines += [
        "",
        "**Welche Klassen?** Die Namen stammen aus BMs ImFusion-Projektdateien (34 Labels: Gefäße, "
        "Organe, Bauchdecke, Zwerchfell). In den Exporten selbst steht keine Namenstabelle, die "
        "Nummerierung ist deshalb eine Annahme, die die Tabelle unten prüft.",
        "",
        f"In diesem Fall belegt: **{len(present)} Labels** "
        f"({', '.join(f'{i} {name(i)}' for i in present)}).",
        "",
    ]
    notes = FIX_NOTES.get(case_id, [])
    if notes:
        lines += ["**Korrekturen (unsere Interpretation, nicht vom Annotator bestätigt):**", ""]
        lines += [f"- {n}" for n in notes] + [""]
    lines += ["**Sind Bauchwand und Zwerchfell dabei?**", ""]
    for i, what in ((24, "Bauchdecke (Bauchwand)"), (23, "Diaphragma (Zwerchfell)")):
        have = {ph: (st or {}).get(i) for ph, st in stats.items()}
        txt = ", ".join(
            f"{ph}: {s['volume_ml']:.0f} mL" if s else f"{ph}: fehlt" for ph, s in have.items()
        )
        lines.append(f"- **{what}**: {txt}. {_fmt_flags(flags.get(i, []))}")
    lines += [
        "",
        "**Für Bano reicht das noch nicht ganz:** Bano braucht Wand, Bauchorgane *als ein Block*, Brustorgane "
        "(Lunge + Herz) und Zwerchfell. Wand und Zwerchfell sind da. Von den Bauchorganen fehlen Magen und "
        "Darm (nur Rektum), **Lunge und Herz fehlen ganz**. Den Bauchorgan-Block und die Brustorgane müssen wir "
        "also selbst ergänzen (z. B. Raum zwischen Wand und Zwerchfell bzw. Lunge per Schwellwert).",
    ]
    lines += [
        "",
        "| # | Label | pre mL | post mL | Dicke mm pre / post | HU-Median pre / post | Ebenen pre / post | Teile (größtes) | Auffälligkeiten |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i in present:
        a, b = (stats.get("pre") or {}).get(i), (stats.get("post") or {}).get(i)
        ref = b or a

        def v(s, k, fmt):
            return format(s[k], fmt) if s else "–"

        lines.append(
            f"| {i} | {name(i)} | {v(a, 'volume_ml', '.1f')} | {v(b, 'volume_ml', '.1f')} | "
            f"{v(a, 'thickness_mm', '.0f')} / {v(b, 'thickness_mm', '.0f')} | "
            f"{v(a, 'hu_median', '.0f')} / {v(b, 'hu_median', '.0f')} | "
            f"{','.join(map(str, a['layers'])) if a else '–'} / {','.join(map(str, b['layers'])) if b else '–'} | "
            f"{ref['ncomp']} ({ref['largest']:.0%}) | {_fmt_flags(flags.get(i, []))} |"
        )
    lines += [
        "",
        "<small>Volumen = Vereinigung über alle Ebenen. Dicke ≈ 2·Volumen/Oberfläche (dünne Schale klein, "
        "kompaktes Organ groß). Teile = zusammenhängende Stücke (26er-Nachbarschaft). Lücken zwischen "
        "Axialschichten werden als Auffälligkeit gemeldet. "
        "Seitenprüfung: Schwerpunkt links/rechts der Körpermitte (LPS, +x = links des Tieres). "
        "Alle Schwellen sind eigene Annahmen.</small>",
    ]
    return "\n".join(lines)


CHECK_DIR = Path(__file__).resolve().parents[1] / "outputs" / "seg_checks"


STATS_VERSION = 2  # bump when analyze() changes


def _stats_key(case_id: str, ph: str, seg: Segmentation) -> str:
    files = [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in seg.files]
    return repr((STATS_VERSION, files, FIXES.get((case_id, ph))))


def run_case(case: Case, cts: dict[Phase, CTVolume], check_copy: bool = False) -> dict:
    """Everything the viewer and the report script need for one case.

    The CT-copy check reads another ~700 MB per phase and is slow on /home/data, so only the
    report script runs it (check_copy=True) and stores the result in outputs/seg_checks/;
    the viewer reuses that file.
    """
    import json

    saved_path = CHECK_DIR / f"{case.case_id}.json"
    saved = json.loads(saved_path.read_text()) if saved_path.is_file() else {}
    import pickle

    stats_path = CHECK_DIR / f"{case.case_id}_stats.pkl"
    try:
        cached = pickle.loads(stats_path.read_bytes()) if stats_path.is_file() else {}
    except Exception:
        cached = {}
    dirty = False
    exports = find_exports(case)
    segs, stats, checks, overlaps = {}, {}, {}, {}
    midline = {ph: body_midline_x(ct) for ph, ct in cts.items()}
    for ph, folder in exports.items():
        if folder is None:
            stats[ph] = None
            continue
        segs[ph] = load(folder, cts[ph], FIXES.get((case.case_id, ph)))
        key = _stats_key(case.case_id, ph, segs[ph])
        if check_copy:
            checks[ph] = ct_copy_check(segs[ph], cts[ph])
        else:
            checks[ph] = saved.get(ph) or {"ok": None, "text": "CT-Kopie nicht geprüft (scripts/seg_report.py)"}
        stats[ph] = cached.get(ph, {}).get("stats") if cached.get(ph, {}).get("key") == key else None
        if stats[ph] is None:
            stats[ph] = analyze(segs[ph], cts[ph])
            cached[ph] = {"key": key, "stats": stats[ph]}
            dirty = True
        overlaps[ph] = overlap_voxels(segs[ph])
    if dirty:
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        tmp = stats_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(cached))
        tmp.replace(stats_path)  # atomic: viewer and report job may write at the same time
    if check_copy and checks:
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        saved_path.write_text(json.dumps(checks, indent=1, default=float))
    flags = quality_flags(stats.get("pre"), stats.get("post"), midline)
    md = report_markdown(case.case_id, exports, segs, stats, checks, overlaps, flags)
    return dict(exports=exports, segs=segs, stats=stats, checks=checks, overlaps=overlaps, flags=flags,
                markdown=md, midline=midline)
