"""Debug interface (step 0): CT slices, overlays, meshes, data overview and logs in the browser.

Tabs:
  Viewer          case switch, CT slices (2D + in 3D), overlay (organ labels or rough regions),
                  body meshes, gas cavity, organ meshes
  Ansicht         orientation + fixed camera views
  Segmentierung   source, classes and quality of the manual organ labels of the current case
  Datenüberblick  metadata tables, HU histogram, tracking per clip, camera-in-gas check
  Logs            this process's own output + the Slurm logs in outputs/logs/

Run on a compute node (loads two CTs), then open it locally through an SSH tunnel:
    sbatch slurm/viewer.sbatch              # node + tunnel command are in outputs/logs/viewer-<id>.out
    # on your laptop:  ssh -L 8080:<node>:8080 <user>@vulcan   ->  http://localhost:8080

Scene units are metres, in each scan's own DICOM patient frame (LPS). Pre and post CT are
NOT registered to each other (no CT-to-CT registration in the dataset, that is step 4), so
their overlap in 3D is only approximate. Camera positions are placed in the POST CT.
"""

from __future__ import annotations

import argparse
import html
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import viser
import viser.transforms as vtf
from scipy import ndimage
from skimage import measure

from . import overview, rough_regions, segmentation
from .data import Case, CTVolume
from .logbuffer import LogBuffer

MM = 0.001  # scene units: metres
REPO = Path(__file__).resolve().parents[1]
LOG_DIR = REPO / "outputs" / "logs"

WINDOWS = {  # name: (level, width) in HU
    "soft tissue": (40, 400),
    "abdomen wide": (0, 800),
    "lung / gas": (-600, 1500),
    "bone": (400, 1800),
}

# local x, local y axes of each slice plane in LPS, and which volume axis it cuts
PLANES = {
    "axial": dict(axis=2, u=0, v=1),
    "coronal": dict(axis=1, u=0, v=2),
    "sagittal": dict(axis=0, u=1, v=2),
}

# "up" direction of the 3D view, in LPS. Mouse orbit turns around this axis.
ORIENTATIONS = {
    "stehend (Kopf oben)": (0.0, 0.0, 1.0),  # +S
    "liegend, Rückenlage (Bauch oben, wie OP-Tisch)": (0.0, -1.0, 0.0),  # -P = anterior
    "liegend, Bauchlage (Rücken oben)": (0.0, 1.0, 0.0),
}
DEFAULT_ORIENTATION = "stehend (Kopf oben)"  # unchanged start view

# camera direction from the body centre, in LPS (+x left, +y posterior, +z superior)
VIEWS = {
    "Anterior (Bauch, Sicht Chirurg)": (0, -1, 0),
    "Posterior (Rücken)": (0, 1, 0),
    "Lateral links": (1, 0, 0),
    "Lateral rechts": (-1, 0, 0),
    "Kranial (vom Kopf)": (0, 0, 1),
    "Kaudal (von den Füßen)": (0, 0, -1),
    "Schräg (anterior-kranial-links)": (0.5, -1, 0.6),
}


def orientation_check(rr: rough_regions.RoughRegions) -> dict:
    """Rough check whether the animal lies on its back in the scanner: bone (mostly spine)
    should sit posterior (+y) of the body centre. Own heuristic, not from the dataset docs."""
    idx = np.argwhere(rr.labels > 0)
    bone = np.argwhere(rr.labels == 3)
    if len(bone) == 0:
        return {"supine": None, "text": "Lage im CT: unklar (kein Knochen gefunden)."}
    dy_mm = (bone[:, 1].mean() - idx[:, 1].mean()) * rr.spacing[1]
    supine = dy_mm > 0
    where = "posterior (hinten)" if supine else "anterior (vorne)"
    lage = "Rückenlage" if supine else "Bauchlage?"
    return {
        "supine": supine,
        "text": f"Lage im CT (grobe Prüfung): Knochen liegen im Mittel {abs(dy_mm):.0f} mm {where} "
        f"vom Körperzentrum → vermutlich {lage}.",
    }


CAM_IN_GAS = (0, 184, 148)  # categorical slot 3 (aqua)
CAM_NOT_IN_GAS = (236, 70, 71)  # categorical slot 8 (red)


# ---------------------------------------------------------------- slice helpers


def take_slice(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """2D slice a[u, v] with the two remaining axes in increasing order.

    Basic slicing, not np.take: np.take needs ~8 s per slice on Fortran-ordered volumes
    (the NIfTI/MetaImage label arrays are), basic slicing a few ms for any memory layout."""
    sl = [slice(None)] * vol.ndim
    sl[axis] = idx
    return np.ascontiguousarray(vol[tuple(sl)])


def window(a: np.ndarray, level: float, width: float) -> np.ndarray:
    lo = level - width / 2
    return (np.clip((a.astype(np.float32) - lo) / width, 0, 1) * 255).astype(np.uint8)


def label_slice(rr: rough_regions.RoughRegions, axis: int, idx: int, shape2d: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour lookup of the coarse label grid for one full-resolution slice."""
    lab = take_slice(rr.labels, axis, min(idx // rr.factor[axis], rr.labels.shape[axis] - 1))
    other = [a for a in range(3) if a != axis]
    iu = np.minimum(np.arange(shape2d[0]) // rr.factor[other[0]], lab.shape[0] - 1)
    iv = np.minimum(np.arange(shape2d[1]) // rr.factor[other[1]], lab.shape[1] - 1)
    return lab[np.ix_(iu, iv)]


def compose(gray: np.ndarray, rgba: np.ndarray | None, alpha: float) -> np.ndarray:
    """Blend an RGBA overlay (uint8, alpha 0 = transparent) onto a gray slice."""
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    if rgba is not None and alpha > 0:
        c = rgba.astype(np.float32)
        a = c[..., 3:4] / 255.0 * alpha
        rgb = rgb * (1 - a) + c[..., :3] * a
    return rgb.astype(np.uint8)


def body_only_rgba(rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Make everything outside the body transparent, so a 3D slice shows only the cross-section."""
    alpha = np.where(labels > 0, 255, 0).astype(np.uint8)
    return np.concatenate([rgb, alpha[..., None]], axis=2)


def to_image(a_uv: np.ndarray) -> np.ndarray:
    """a[u, v] -> image rows = v descending (top = +v), cols = u ascending."""
    return np.ascontiguousarray(np.swapaxes(a_uv, 0, 1)[::-1])


def radiological_2d(name: str, a_uv: np.ndarray) -> np.ndarray:
    """2D panel orientation. axial: anterior up, patient left on the right.
    coronal/sagittal: superior up."""
    if name == "axial":
        return np.ascontiguousarray(np.swapaxes(a_uv, 0, 1))  # rows = P ascending (A on top)
    return to_image(a_uv)


def aspect_fix(img: np.ndarray, row_mm: float, col_mm: float, max_side: int = 512) -> np.ndarray:
    h_mm, w_mm = img.shape[0] * row_mm, img.shape[1] * col_mm
    s = max_side / max(h_mm, w_mm)
    zoom = (h_mm * s / img.shape[0], w_mm * s / img.shape[1]) + (1,) * (img.ndim - 2)
    return ndimage.zoom(img, zoom, order=1)


def plane_pose(name: str, ct: CTVolume, idx: int):
    p = PLANES[name]
    ex = np.eye(3)[p["u"]]
    ey = np.eye(3)[p["v"]]
    R = np.c_[ex, ey, np.cross(ex, ey)]
    center_idx = (np.array(ct.data.shape) - 1) / 2.0
    center_idx[p["axis"]] = idx
    pos = ct.index_to_lps(center_idx) * MM
    w = ct.data.shape[p["u"]] * ct.spacing[p["u"]] * MM
    h = ct.data.shape[p["v"]] * ct.spacing[p["v"]] * MM
    return vtf.SO3.from_matrix(R).wxyz, pos, w, h


def decimated(mesh, target_faces: int):
    if len(mesh.faces) > target_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
    return mesh


def gas_surface(rr: rough_regions.RoughRegions, ct: CTVolume):
    mask = rr.labels == 4
    if mask.sum() < 10:
        return None
    verts, faces, _, _ = measure.marching_cubes(mask.astype(np.float32), 0.5, spacing=tuple(rr.spacing))
    return (verts + ct.origin) * MM, faces


def code_block(text: str) -> str:
    return (
        '<pre style="font-size:11px;line-height:1.35;max-height:520px;overflow:auto;'
        'background:#f6f6f6;color:#191919;padding:8px;border-radius:4px;white-space:pre-wrap">'
        f"{html.escape(text) or '(leer)'}</pre>"
    )


# ---------------------------------------------------------------- per-case state

OVERLAYS = ["Organe (Segmentierung)", "Schwellwert-Regionen", "aus"]
ORGAN_ALL = "alle"


def case_label(case_id: str) -> str:
    return f"Fall {case_id.rsplit('_', 1)[-1]} · {case_id}"


def load_case(case_id: str, args) -> dict:
    t0 = time.time()
    case = Case(case_id)
    print(f"case {case.case_id}: {case.dir}", flush=True)
    data: dict[str, dict] = {}
    for phase in ("pre", "post"):
        t = time.time()
        ct = case.load_ct(phase)
        rr = rough_regions.compute(ct, fill=args.fill)
        body = decimated(case.load_body_mesh(phase), args.mesh_faces)
        data[phase] = dict(ct=ct, rr=rr, body=body, gas=gas_surface(rr, ct))
        print(f"[{case_id} {phase}] {ct.name}: {ct.data.shape}, loaded in {time.time() - t:.0f} s", flush=True)
        print(f"[{case_id} {phase}] rough stats {rr.stats}", flush=True)

    meta = case.h5_meta()
    cam_lps, _ = overview.camera_positions_post_lps(case)
    cam_res = overview.camera_in_gas(cam_lps, data["post"]["ct"], data["post"]["rr"])
    print(f"[{case_id}] camera check: {cam_res['n']} positions, {cam_res['in_largest_gas']:.1%} in largest gas component", flush=True)
    labs, counts = np.unique(cam_res["labels"], return_counts=True)
    print(f"[{case_id}] camera labels: " + ", ".join(f"{rough_regions.LABELS[l]}={c}" for l, c in zip(labs, counts)), flush=True)
    print(
        f"[{case_id}] camera HU (full res): in volume {cam_res['in_volume']:.1%}, < -900 HU {cam_res['hu_below_-900']:.1%}, "
        f"percentiles 5/50/95 {np.percentile(cam_res['hu'], [5, 50, 95]).round(0)}",
        flush=True,
    )
    seg = None
    if not args.classic:
        t = time.time()
        seg = segmentation.run_case(case, {ph: d["ct"] for ph, d in data.items()})
        found = {ph: (f.name if f else None) for ph, f in seg["exports"].items()}
        print(f"[{case_id}] segmentation {found}, {time.time() - t:.0f} s", flush=True)
        for ph, c in seg["checks"].items():
            print(f"[{case_id} {ph}] {c['text']}", flush=True)
    supine = orientation_check(data["post"]["rr"])
    print(f"[{case_id}] orientation check: {supine['text']}", flush=True)
    print(f"[{case_id}] ready after {time.time() - t0:.0f} s", flush=True)
    return dict(case=case, data=data, meta=meta, cam_lps=cam_lps, cam_res=cam_res, seg=seg, supine=supine,
                organ_meshes={})


class CaseCache:
    """Loads each case once; other cases are preloaded in the background after start."""

    def __init__(self, args):
        self.args = args
        self.states: dict[str, dict] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.errors: dict[str, str] = {}
        self._guard = threading.Lock()

    def get(self, case_id: str) -> dict:
        with self._guard:
            lk = self.locks.setdefault(case_id, threading.Lock())
        with lk:
            if case_id not in self.states:
                try:
                    self.states[case_id] = load_case(case_id, self.args)
                except Exception:
                    self.errors[case_id] = traceback.format_exc()
                    print(self.errors[case_id], flush=True)
                    raise
            return self.states[case_id]

    def preload(self, case_ids: list[str]) -> None:
        def run():
            for cid in case_ids:
                try:
                    self.get(cid)
                except Exception:
                    pass

        threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------- app


def main() -> None:
    logs = LogBuffer().install()

    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="211116_animal_trial_10", help="case shown at start")
    ap.add_argument("--cases", default=None,
                    help="comma-separated cases offered in the case switch (not with --classic)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--mesh-faces", type=int, default=150_000)
    ap.add_argument("--fill", choices=["slices", "3d"], default="slices",
                    help="3d = first version (12.12.), gas cavity not detected when it leaks to the outside")
    ap.add_argument("--classic", action="store_true",
                    help="first look (12.12.): light theme, opaque 3D slices on by default, 2D views at the bottom")
    ap.add_argument("--registration", action="store_true", help="Track B review for --case and optional --cases")
    ap.add_argument("--ground-truth", action="store_true", help="Single-case native post candidate review")
    ap.add_argument("--candidate-source", choices=["initial", "fallback", "nninteractive", "refined"], default="initial")
    ap.add_argument("--evaluation", action="store_true", help="Cached Track B evaluation for all completed cases")
    args = ap.parse_args()
    if args.evaluation:
        from .evaluation_viewer import serve
        serve(args.port, args.case)
        return
    if args.ground_truth and (args.classic or args.registration or args.cases):
        ap.error("--ground-truth uses --case only, with native post layers")
    extra = args.cases or (args.case if args.registration or args.ground_truth else "211116_animal_trial_10,210914_animal_trial_03")
    cases = [args.case] if args.classic else list(dict.fromkeys([args.case, *extra.split(",")]))

    cache = CaseCache(args)
    cur = {"id": args.case}
    cache.get(args.case)

    def S() -> dict:
        return cache.get(cur["id"])

    server = viser.ViserServer(host="0.0.0.0", port=args.port, label="Insufflation")
    server.scene.set_up_direction("+z")  # LPS: +z = superior
    if args.classic:
        server.gui.configure_theme(dark_mode=False)
    else:
        server.gui.configure_theme(dark_mode=True, control_width="large", show_share_button=False)
        server.gui.main_panel.dock_right()
    lock = threading.RLock()

    tabs = server.gui.add_tab_group()
    tab_view = tabs.add_tab("Viewer", viser.Icon.VIEWFINDER)
    tab_cam = None if args.classic else tabs.add_tab("Ansicht", viser.Icon.CAMERA)
    tab_seg = None if args.classic else tabs.add_tab("Segmentierung", viser.Icon.SHAPE)
    tab_data = tabs.add_tab("Datenüberblick", viser.Icon.TABLE)
    tab_logs = tabs.add_tab("Logs", viser.Icon.FILE_TEXT)

    def intro_md(st: dict) -> str:
        has_seg = st["seg"] is not None and any(st["seg"]["exports"].values())
        seg_txt = (
            "Organ-Overlay = *manuelle Segmentierung* (Details im Tab **Segmentierung**)."
            if has_seg
            else "Für diesen Fall gibt es **keine Organsegmentierung**, Overlay = *grobe Schwellwert-Regionen*."
        )
        if args.classic:
            seg_txt = "Overlay = *grobe Schwellwert-Regionen* (Platzhalter, noch keine Organsegmentierungen)."
        return (
            f"**{st['case'].case_id}** · Schritt 0\n\n{seg_txt} "
            "Pre und post liegen in getrennten Scanner-Frames, nicht registriert."
        )

    # ================= Tab: Viewer =================
    st0 = S()
    with tab_view:
        g_case = g_case_status = None
        if not args.classic:
            g_case = server.gui.add_dropdown("Fall", [case_label(c) for c in cases], initial_value=case_label(args.case))
            g_case_status = server.gui.add_markdown("")
        g_intro = server.gui.add_markdown(intro_md(st0))
        with server.gui.add_folder("2D views", order=1000.0 if args.classic else None):
            blank = np.zeros((8, 8, 3), np.uint8)
            g_img = {name: server.gui.add_image(blank, label=name, format="jpeg") for name in PLANES}
        with server.gui.add_folder("CT slices"):
            g_phase = server.gui.add_dropdown("CT", ["pre", "post"], initial_value="post")
            g_win = server.gui.add_dropdown("Window", list(WINDOWS), initial_value="abdomen wide")
            maxshape = np.max([d["ct"].data.shape for d in st0["data"].values()], axis=0)
            g_idx = {
                "axial": server.gui.add_slider("Axial (S)", 0, int(maxshape[2]) - 1, 1, int(maxshape[2]) // 2),
                "coronal": server.gui.add_slider("Coronal (P)", 0, int(maxshape[1]) - 1, 1, int(maxshape[1]) // 2),
                "sagittal": server.gui.add_slider("Sagittal (L)", 0, int(maxshape[0]) - 1, 1, int(maxshape[0]) // 2),
            }
            g_overlay = g_focus = g_focus_info = None
            if not args.classic:
                g_overlay = server.gui.add_dropdown("Overlay", OVERLAYS, initial_value=OVERLAYS[0])
                g_focus = server.gui.add_dropdown(
                    "Label hervorheben", [ORGAN_ALL],
                    hint="Nur dieses Label einfärben und die Schnitte auf seinen Schwerpunkt setzen",
                )
                g_focus_info = server.gui.add_markdown("")
            g_alpha = server.gui.add_slider("Overlay opacity", 0.0, 1.0, 0.05, 0.6)
            g_planes3d = server.gui.add_checkbox(
                "Schnitte auch in 3D", args.classic, hint="Nur der Körperquerschnitt, Luft außen ist transparent"
            )
            g_legend = server.gui.add_markdown("")
        with server.gui.add_folder("Meshes"):
            g_body = {ph: server.gui.add_checkbox(f"Body surface {ph}", ph == "post") for ph in ("pre", "post")}
            g_gas = {ph: server.gui.add_checkbox(f"Largest gas component {ph}", ph == "post") for ph in ("pre", "post")}
            g_mesh_opacity = server.gui.add_slider("Body opacity", 0.05, 1.0, 0.05, 0.35)
            g_cam = server.gui.add_checkbox("Kamerapositionen (im Post-CT)", True)
            server.gui.add_markdown(
                "Kamera: <span style='color:#00b894'>●</span> in größter Gaskomponente · "
                "<span style='color:#ec4647'>●</span> sonst"
            )
        g_org_phase = g_org_groups = g_org_opacity = g_org_status = None
        if not args.classic:
            with server.gui.add_folder("Organe in 3D"):
                g_org_phase = server.gui.add_dropdown("Segmentierung", ["aus", "pre", "post"], initial_value="aus",
                                                      hint="Beim ersten Einschalten werden die Flächen berechnet (~1 min)")
                g_org_groups = {g: server.gui.add_checkbox(g, g in ("Organe", "Bauchwand / Zwerchfell"))
                                for g in segmentation.GROUPS}
                g_org_opacity = server.gui.add_slider("Organ opacity", 0.1, 1.0, 0.05, 0.8)
                g_org_status = server.gui.add_markdown("")

    ROUGH_LEGEND = (
        "Overlay: <span style='color:#e6785a'>■</span> Gewebe · "
        "<span style='color:#3ca0ff'>■</span> Luft im Körper · "
        "<span style='color:#28dc78'>■</span> größte Gaskomponente · "
        "<span style='color:#999'>■</span> Knochen"
    )

    def organ_legend(st: dict, ph: str) -> str:
        stats = (st["seg"] or {}).get("stats", {}).get(ph) if st["seg"] else None
        if not stats:
            return f"Keine Organlabels für {ph}."
        items = [
            f"<span style='color:rgb{segmentation.LABELS.get(i, ('', (255, 255, 255)))[1]}'>■</span> {i} {segmentation.name(i)}"
            for i in sorted(stats)
        ]
        return "Labels (" + ph + "): " + " · ".join(items)

    def overlay_mode() -> str:
        return OVERLAYS[1] if g_overlay is None else g_overlay.value

    def focus_idx() -> int | None:
        if g_focus is None or g_focus.value == ORGAN_ALL:
            return None
        return int(g_focus.value.split(" ", 1)[0])

    # ================= Tab: Segmentierung =================
    g_seg_md = None
    if tab_seg is not None:
        with tab_seg:
            g_seg_md = server.gui.add_markdown("")

    # ================= Tab: Datenüberblick (rebuilt per case) =================
    data_handles: list = []

    def build_overview(st: dict) -> None:
        for h in data_handles:
            h.remove()
        data_handles.clear()
        data, case, meta = st["data"], st["case"], st["meta"]
        cts = {ph: d["ct"] for ph, d in data.items()}
        rrs = {ph: d["rr"] for ph, d in data.items()}
        with tab_data:
            data_handles.append(server.gui.add_markdown(overview.metadata_markdown(case, meta, cts, rrs)))
            data_handles.append(server.gui.add_markdown(overview.camera_markdown(st["cam_res"])))
            data_handles.append(server.gui.add_plotly(overview.hu_histogram(cts), aspect=0.7))
            data_handles.append(server.gui.add_plotly(overview.clip_tracking(meta), aspect=0.6))
            f1 = server.gui.add_folder("Rohdaten: ct.json", expand_by_default=False)
            with f1:
                import json

                server.gui.add_html(code_block(json.dumps(case.ct_manifest, indent=1)))
            f2 = server.gui.add_folder("Rohdaten: h5-Attribute", expand_by_default=False)
            with f2:
                skip = {"clips", "ct", "keep_segments"}
                server.gui.add_html(code_block("\n".join(f"{k}: {v}" for k, v in meta.items() if k not in skip)))
            data_handles.extend([f1, f2])

    # ================= Tab: Logs =================
    with tab_logs:
        server.gui.add_markdown("**Viewer-Prozess** (dieser Server, letzte 300 Zeilen)")
        g_own = server.gui.add_html(code_block(logs.text()))
        server.gui.add_markdown(f"**Slurm-Logs** in `outputs/logs/`")

        def log_files() -> list[str]:
            files = sorted(LOG_DIR.glob("*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
            files += sorted(LOG_DIR.glob("*.err"), key=lambda p: p.stat().st_mtime, reverse=True)
            return [p.name for p in files] or ["(keine)"]

        g_file = server.gui.add_dropdown("Datei", log_files())
        g_tail = server.gui.add_slider("Letzte Zeilen", 50, 2000, 50, 300)
        g_file_view = server.gui.add_html(code_block(""))
        g_refresh = server.gui.add_button("Aktualisieren", icon=viser.Icon.REFRESH)
        g_auto = server.gui.add_checkbox("Automatisch alle 5 s", True)

    def refresh_logs(_=None) -> None:
        g_own.content = code_block(logs.text())
        opts = log_files()
        if tuple(opts) != tuple(g_file.options):
            g_file.options = opts
        p = LOG_DIR / g_file.value
        if p.is_file():
            lines = p.read_text(errors="replace").splitlines()[-int(g_tail.value):]
            g_file_view.content = code_block("\n".join(lines))
        else:
            g_file_view.content = code_block("")

    g_refresh.on_click(refresh_logs)
    g_file.on_update(refresh_logs)
    g_tail.on_update(refresh_logs)

    # ================= scene =================
    colors = {"pre": (37, 125, 224), "post": (244, 114, 48)}  # same slots as the charts
    scene_h: dict[str, object] = {}
    plane_h: dict[str, object] = {}
    organ_h: dict[str, object] = {}
    view = {}

    def clear_scene() -> None:
        for d in (scene_h, plane_h, organ_h):
            for h in d.values():
                h.remove()
            d.clear()

    def build_scene(st: dict) -> None:
        clear_scene()
        for ph, d in st["data"].items():
            m = d["body"]
            scene_h[f"body_{ph}"] = server.scene.add_mesh_simple(
                f"/body/{ph}", np.asarray(m.vertices) * MM, np.asarray(m.faces), color=colors[ph],
                opacity=g_mesh_opacity.value, side="double", visible=g_body[ph].value,
            )
            if d["gas"] is not None:
                scene_h[f"gas_{ph}"] = server.scene.add_mesh_simple(
                    f"/gas/{ph}", d["gas"][0], d["gas"][1], color=(40, 220, 120), opacity=0.6,
                    visible=g_gas[ph].value,
                )
        cam_res = st["cam_res"]
        cam_colors = np.where((cam_res["labels"] == 4)[:, None], CAM_IN_GAS, CAM_NOT_IN_GAS).astype(np.uint8)
        scene_h["cam"] = server.scene.add_point_cloud(
            "/camera/positions", (st["cam_lps"] * MM).astype(np.float32), cam_colors, point_size=0.003,
            point_shape="circle", visible=g_cam.value,
        )
        bounds = st["data"]["post"]["body"].bounds * MM
        view["center"] = bounds.mean(axis=0)
        view["size"] = float(np.max(bounds[1] - bounds[0]))

    def overlay_rgba(st: dict, ph: str, axis: int, idx: int, rr_lab: np.ndarray) -> np.ndarray | None:
        mode = overlay_mode()
        if mode == "aus":
            return None
        seg = st["seg"]["segs"].get(ph) if st["seg"] else None
        if mode == OVERLAYS[0] and seg is not None:
            fi = focus_idx()
            if fi is None:
                return segmentation.LUT[take_slice(seg.combined, axis, idx)]
            m = np.zeros_like(take_slice(seg.combined, axis, idx), dtype=bool)
            for L in seg.layers:
                m |= take_slice(L, axis, idx) == fi
            return segmentation.LUT[np.where(m, fi, 0).astype(np.uint8)]
        return rough_regions.COLORS[rr_lab]

    def refresh(_=None) -> None:
        with lock:
            try:
                st = S()
                ph = g_phase.value
                d = st["data"][ph]
                ct, rr = d["ct"], d["rr"]
                level, width = WINDOWS[g_win.value]
                for name, p in PLANES.items():
                    idx = min(int(g_idx[name].value), ct.data.shape[p["axis"]] - 1)
                    s = take_slice(ct.data, p["axis"], idx)
                    lab = label_slice(rr, p["axis"], idx, s.shape)
                    rgb_uv = compose(window(s, level, width), overlay_rgba(st, ph, p["axis"], idx, lab), g_alpha.value)
                    g_img[name].image = aspect_fix(radiological_2d(name, rgb_uv), ct.spacing[p["v"]], ct.spacing[p["u"]])
                    wxyz, pos, w, h = plane_pose(name, ct, idx)
                    if name in plane_h:
                        plane_h.pop(name).remove()
                    if not g_planes3d.value:
                        continue  # skip the 3D upload entirely when hidden
                    if args.classic:  # opaque slice incl. the black air around the body
                        img3d, fmt = to_image(rgb_uv), "jpeg"
                    else:
                        img3d, fmt = to_image(body_only_rgba(rgb_uv, lab)), "png"
                    plane_h[name] = server.scene.add_image(
                        f"/slices/{name}", img3d, w, h, format=fmt, wxyz=wxyz, position=pos,
                    )
                if overlay_mode() == OVERLAYS[0] and st["seg"] is not None and st["seg"]["segs"].get(ph) is not None:
                    g_legend.content = organ_legend(st, ph)
                elif overlay_mode() == "aus":
                    g_legend.content = ""
                else:
                    g_legend.content = ROUGH_LEGEND
            except Exception:
                print(traceback.format_exc(), flush=True)

    def refresh_meshes(_=None) -> None:
        for ph in ("pre", "post"):
            if f"body_{ph}" in scene_h:
                scene_h[f"body_{ph}"].visible = g_body[ph].value
                scene_h[f"body_{ph}"].opacity = g_mesh_opacity.value
            if f"gas_{ph}" in scene_h:
                scene_h[f"gas_{ph}"].visible = g_gas[ph].value
        if "cam" in scene_h:
            scene_h["cam"].visible = g_cam.value

    def refresh_organs(_=None) -> None:
        if g_org_phase is None:
            return
        with lock:
            st = S()
            ph = g_org_phase.value
            for h in organ_h.values():
                h.remove()
            organ_h.clear()
            if ph == "aus":
                g_org_status.content = ""
                return
            seg = st["seg"]["segs"].get(ph) if st["seg"] else None
            if seg is None:
                g_org_status.content = f"Keine Segmentierung für {ph}."
                return
            wanted = [i for g, h in g_org_groups.items() if h.value for i in segmentation.GROUPS[g]]
            present = sorted(st["seg"]["stats"][ph])
            cache_m = st["organ_meshes"].setdefault(ph, {})
            todo = [i for i in present if i in wanted and i not in cache_m]
            t = time.time()
            for n, i in enumerate(todo, 1):
                g_org_status.content = f"berechne Flächen … {n}/{len(todo)} ({segmentation.name(i)})"
                try:
                    cache_m[i] = segmentation.label_mesh(seg, st["data"][ph]["ct"], i)
                except Exception:
                    print(traceback.format_exc(), flush=True)
                    cache_m[i] = None
            if todo:
                print(f"[{st['case'].case_id} {ph}] organ meshes: {len(todo)} in {time.time() - t:.0f} s", flush=True)
            shown = 0
            for i in present:
                if i not in wanted or cache_m.get(i) is None:
                    continue
                v, f = cache_m[i]
                organ_h[str(i)] = server.scene.add_mesh_simple(
                    f"/organs/{ph}/{i:02d}", v, f, color=segmentation.LABELS.get(i, ("", (255, 255, 255)))[1],
                    opacity=g_org_opacity.value, side="double",
                )
                shown += 1
            g_org_status.content = (
                f"{shown} Organflächen ({ph}), aus dem Labelgitter (2er-Raster, ~2 mm). "
                "Achtung: Segmentierung liegt im eigenen CT-Frame, pre und post nicht registriert."
            )

    for h in [g_phase, g_win, g_alpha, g_planes3d, *g_idx.values()] + ([g_overlay] if g_overlay else []):
        h.on_update(refresh)
    for h in [*g_body.values(), *g_gas.values(), g_mesh_opacity, g_cam]:
        h.on_update(refresh_meshes)
    if g_org_phase is not None:
        for h in [g_org_phase, g_org_opacity, *g_org_groups.values()]:
            h.on_update(refresh_organs)

    def update_focus_options(st: dict) -> None:
        if g_focus is None:
            return
        stats = (st["seg"] or {}).get("stats", {}) if st["seg"] else {}
        ids = sorted(set().union(*[set(s) for s in stats.values() if s])) if stats else []
        g_focus.options = [ORGAN_ALL] + [f"{i} {segmentation.name(i)}" for i in ids]
        g_focus.value = ORGAN_ALL
        g_focus.disabled = not ids
        g_focus_info.content = (
            "" if ids else "<small>Für diesen Fall gibt es keine Organlabels, daher nichts hervorzuheben. "
            "Wechsle oben auf **Fall 03**.</small>"
        )

    def on_focus(_=None) -> None:
        try:
            fi = focus_idx()
            st = S()
            ph = g_phase.value
            stats = (st["seg"]["stats"].get(ph) or {}) if st["seg"] else {}
            print(f"[{st['case'].case_id}] Label hervorheben: {g_focus.value} ({ph})", flush=True)
            if fi is None:
                g_focus_info.content = ""
            elif fi not in stats:
                g_focus_info.content = f"<small>Label {fi} gibt es im **{ph}**-Scan nicht. CT oben auf das andere umstellen.</small>"
            else:
                s = stats[fi]
                ijk = np.round(st["data"][ph]["ct"].lps_to_index(s["centroid"])).astype(int)
                for name, p in PLANES.items():
                    g_idx[name].value = int(ijk[p["axis"]])
                g_focus_info.content = (
                    f"<small>**{fi} {s['name']}** ({ph}): {s['volume_ml']:.1f} mL, Dicke ~{s['thickness_mm']:.0f} mm, "
                    f"HU-Median {s['hu_median']:.0f}, Ebene(n) {', '.join(map(str, s['layers']))}, "
                    f"{s['ncomp']} Teil(e). Schnitte auf Schwerpunkt gesetzt "
                    f"(axial {ijk[2]}, coronal {ijk[1]}, sagittal {ijk[0]}).</small>"
                )
            if overlay_mode() != OVERLAYS[0] and fi is not None:
                g_overlay.value = OVERLAYS[0]  # triggers refresh
            refresh()
        except Exception:
            print(traceback.format_exc(), flush=True)

    if g_focus is not None:
        g_focus.on_update(on_focus)
        g_phase.on_update(lambda _: focus_idx() is not None and on_focus())

    # ================= Tab: Ansicht (orientation + fixed camera views) =================
    default_offset = np.array([0.0, -0.9, 0.4])  # the original start view: from anterior, slightly above
    g_orient = g_dist = g_supine = None
    g_views = {}
    if tab_cam is not None:
        with tab_cam:
            server.gui.add_markdown(
                "Maus in der 3D-Szene: **links ziehen** = drehen, **rechts ziehen / Shift** = verschieben, "
                "**Mausrad** = zoomen. Drehen geht um die *Oben*-Richtung herum, deshalb hier die Ausrichtung wählen."
            )
            g_orient = server.gui.add_dropdown("Ausrichtung", list(ORIENTATIONS), initial_value=DEFAULT_ORIENTATION)
            g_supine = server.gui.add_markdown("")
            with server.gui.add_folder("Feste Ansichten"):
                g_views = {name: server.gui.add_button(name) for name in VIEWS}
            g_dist = server.gui.add_slider("Abstand (m)", 0.1, 10.0, 0.01, 1.5)
            g_reset = server.gui.add_button("Startansicht", icon=viser.Icon.HOME)

    def set_view(client: viser.ClientHandle, direction: np.ndarray | None, dist: float | None = None) -> None:
        up = np.array(ORIENTATIONS[g_orient.value if g_orient else DEFAULT_ORIENTATION], dtype=float)
        center = view["center"]
        if direction is None:  # start view
            offset = default_offset.copy()
        else:
            d = np.asarray(direction, dtype=float)
            d /= np.linalg.norm(d)
            if abs(d @ up) > 0.99:  # looking straight along "up": tilt a little so the orbit is defined
                d = d + 0.05 * np.roll(up, 1)
                d /= np.linalg.norm(d)
            offset = d * (dist if dist is not None else g_dist.value)
        with client.atomic():
            client.camera.up_direction = tuple(up)
            client.camera.look_at = tuple(center)
            client.camera.position = tuple(center + offset)

    def current_direction(client: viser.ClientHandle) -> np.ndarray:
        d = np.asarray(client.camera.position) - np.asarray(client.camera.look_at)
        n = np.linalg.norm(d)
        return d / n if n > 1e-9 else default_offset / np.linalg.norm(default_offset)

    for name, h in g_views.items():
        h.on_click(lambda ev, d=VIEWS[name]: set_view(ev.client, np.array(d)))
    if tab_cam is not None:
        g_reset.on_click(lambda ev: set_view(ev.client, None))
        g_orient.on_update(lambda _: on_orient())
        g_dist.on_update(lambda ev: ev.client is not None and set_view(ev.client, current_direction(ev.client)))

    def on_orient() -> None:
        for client in server.get_clients().values():
            set_view(client, current_direction(client), float(np.linalg.norm(
                np.asarray(client.camera.position) - np.asarray(client.camera.look_at))))

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        set_view(client, None)

    # ================= case switch =================
    remove_registration = None

    def apply_case(st: dict) -> None:
        nonlocal remove_registration
        with lock:
            if args.registration:
                from .registration_viewer import add_registration
                if remove_registration:
                    remove_registration()
                    remove_registration = None
                remove_registration = add_registration(server, tabs, st, PLANES, WINDOWS, window)
            g_intro.content = intro_md(st)
            maxshape = np.max([d["ct"].data.shape for d in st["data"].values()], axis=0)
            for name, p in PLANES.items():
                g_idx[name].max = int(maxshape[p["axis"]]) - 1
                g_idx[name].value = int(maxshape[p["axis"]]) // 2
            build_scene(st)
            build_overview(st)
            if g_seg_md is not None:
                g_seg_md.content = st["seg"]["markdown"] if st["seg"] else ""
            if g_supine is not None:
                g_supine.content = f"<small>{st['supine']['text']}</small>"
                size = view["size"]
                g_dist.min, g_dist.max = round(0.3 * size, 3), round(5 * size, 3)
                g_dist.step = max(round(size / 50, 3), 0.001)
                g_dist.value = round(1.5 * size, 3)
            update_focus_options(st)
            if g_overlay is not None:
                has = st["seg"] is not None and any(st["seg"]["exports"].values())
                g_overlay.value = OVERLAYS[0] if has else OVERLAYS[1]
            if g_org_phase is not None:
                g_org_phase.value = "aus"
        refresh()
        refresh_organs()
        for client in server.get_clients().values():
            set_view(client, None)

    if g_case is not None:
        by_label = {case_label(c): c for c in cases}

        def on_case(_=None) -> None:
            cid = by_label[g_case.value]
            print(f"Fallwechsel -> {cid}", flush=True)
            if cid == cur["id"]:
                return
            loaded = cid in cache.states
            g_case_status.content = "" if loaded else f"lade {cid} … (einige Minuten, Fortschritt im Tab Logs)"
            try:
                st = cache.get(cid)
            except Exception:
                g_case_status.content = f"**Fehler beim Laden von {cid}**, siehe Logs."
                return
            cur["id"] = cid
            apply_case(st)
            g_case_status.content = ""

        g_case.on_update(on_case)

    if args.registration or args.ground_truth:
        for control in (*g_body.values(), *g_gas.values(), g_cam):
            control.value = False
    apply_case(st0)
    if args.ground_truth:
        from .ground_truth_viewer import add_ground_truth
        add_ground_truth(server, tabs, st0, args.candidate_source)
    refresh_logs()
    print(f"viewer ready on port {args.port}", flush=True)
    cache.preload([c for c in cases if c != args.case])
    while True:
        time.sleep(5)
        if g_auto.value:
            try:
                refresh_logs()
            except Exception:
                pass


if __name__ == "__main__":
    main()
