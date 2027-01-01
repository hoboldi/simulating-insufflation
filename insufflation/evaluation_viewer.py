"""Viser view of cached Track B scores, with no CT loading or scoring."""
import asyncio
from dataclasses import dataclass
from functools import lru_cache
import json
from threading import Event

import fast_simplification
import numpy as np
import viser

from .data import REPO_ROOT
from .evaluation import STRUCTURES
from .registration import apply

COLORS = ((245, 153, 89), (160, 133, 255), (112, 218, 165))
SCALE_MM = 30
DISPLAY_TARGET_FACES = 80_000


@dataclass(frozen=True)
class Selection:
    case: str
    run: str
    mode: str
    alignment: str
    structures: tuple[str, ...]
    source: bool
    target: bool
    errors: bool

    def label(self):
        return f"{self.case[-2:]} / {self.run} / {self.mode} / {self.alignment}"


class LatestScene:
    """All requests and commits run on Viser's event loop. Only preparation blocks."""

    def __init__(self, prepare, commit, status, debounce=.075):
        self.prepare = prepare
        self.commit = commit
        self.status = status
        self.debounce = debounce
        self.requested = self.displayed = None
        self.task = None
        self.obsolete = Event()

    def request(self, selection):
        if selection == self.requested and (self.task is not None or selection == self.displayed):
            return
        self.obsolete.set()
        self.obsolete = Event()
        self.requested = selection
        self.status(selection, self.displayed, None)
        if self.task is None:
            self.task = asyncio.create_task(self.drain())

    async def drain(self):
        try:
            while self.requested != self.displayed:
                selection, obsolete = self.requested, self.obsolete
                await asyncio.sleep(self.debounce)
                if obsolete.is_set():
                    continue
                try:
                    scene = await asyncio.to_thread(self.prepare, selection, obsolete)
                    if obsolete.is_set():
                        continue
                    self.commit(selection, scene)
                except Exception as exc:
                    if obsolete.is_set():
                        continue
                    self.status(selection, self.displayed, str(exc))
                    print(f"Evaluation viewer could not load {selection.label()}: {exc}", flush=True)
                    return
                self.displayed = selection
        finally:
            self.task = None


def error_colors(errors):
    fraction = np.clip(np.nan_to_num(errors) / SCALE_MM, 0, 1)
    rgb = np.column_stack((40 + 215*fraction, 185 - 115*fraction, 245 - 205*fraction))
    rgb[~np.isfinite(errors)] = (125, 125, 125)
    return rgb.astype(np.uint8)


class SceneCache:
    def __init__(self, root, summaries):
        self.root = root
        self.summaries = summaries
        self.inverse = {case: np.linalg.inv(s["registration"]) for case, s in summaries.items()}
        self.center = lru_cache(maxsize=4)(self.center)
        self.source = lru_cache(maxsize=48)(self.source)
        self.target_preview = lru_cache(maxsize=24)(self.target_preview)
        self.target = lru_cache(maxsize=24)(self.target)
        self.colors = lru_cache(maxsize=96)(self.colors)

    def center(self, case):
        with np.load(self.root / case / "do_nothing.npz") as mesh:
            # One origin per case keeps the target stationary when the run changes.
            v = mesh["skin_v"]
            return (v.min(axis=0) + v.max(axis=0)) / 2

    def source(self, case, run, name):
        with np.load(self.root / case / f"{run}.npz") as mesh:
            return ((mesh[name + "_v"] - self.center(case)) / 1000).astype(np.float32), mesh[name + "_f"].astype(np.uint32)

    def target_preview(self, case, mode, name):
        with np.load(self.root / case / f"{mode}-{name}.npz") as mesh:
            vertices, faces = mesh["vertices"], mesh["faces"]
        if len(faces) > DISPLAY_TARGET_FACES:
            vertices, faces = fast_simplification.simplify(
                vertices, faces, target_count=DISPLAY_TARGET_FACES, preserve_border=True)
        return vertices, faces.astype(np.uint32)

    def target(self, case, mode, alignment, name):
        v, faces = self.target_preview(case, mode, name)
        if alignment == "identity":
            v = apply(self.inverse[case], v)
        return ((v - self.center(case)) / 1000).astype(np.float32), faces

    def colors(self, case, run, mode, alignment, name):
        with np.load(self.root / case / f"errors-{mode}-{alignment}.npz") as maps:
            return error_colors(maps[f"{run}_{name}"])

    def prepare(self, selection, obsolete):
        case, run, mode, alignment = selection.case, selection.run, selection.mode, selection.alignment
        layers = {}
        for name, color in zip(STRUCTURES, COLORS):
            if obsolete.is_set():
                return None
            if name not in selection.structures:
                continue
            prefix = f"/evaluation/{name}"
            if selection.source or selection.errors:
                v, f = self.source(case, run, name)
            if selection.source:
                layers[prefix + "/source"] = (
                    (case, run, selection.errors), (v, f),
                    dict(color=(240, 240, 245), opacity=.3 if selection.errors else .7))
            if selection.errors and not obsolete.is_set():
                layers[prefix + "/errors"] = (
                    (case, run, mode, alignment), (v, self.colors(case, run, mode, alignment, name)),
                    dict(point_size=.002))
            if selection.target and not obsolete.is_set():
                layers[prefix + "/target"] = (
                    (case, mode, alignment), self.target(case, mode, alignment, name),
                    dict(color=color, opacity=.25, side="double"))
        return layers, *metric_text(self.summaries[case], selection)


def metric_text(summary, selection):
    arm = summary["results"][selection.mode][selection.alignment]
    state = summary["sources"][selection.run]
    labels = {None: "—", True: "yes", False: "no"}
    warning = (
        f"**Provisional segmentation and alignment.** Primary {summary['selection']['primary'] or 'unset'}. "
        f"{state['kind'].replace('_', ' ').capitalize()}. "
        f"Strict pass **{labels[state.get('strict')]}**. Usable **{labels[state.get('usable')]}**."
    )
    lines = ["| Structure | Pre CT | Run mean | SD | P95 | Reverse | Improvement |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in STRUCTURES:
        m = arm[selection.run][name]
        f = m["forward"]
        lines.append(f"| {name.replace('_', ' ')} | {arm['do_nothing'][name]['forward']['mean']:.2f} | "
                     f"{f['mean']:.2f} | {f['sd']:.2f} | {f['p95']:.2f} | "
                     f"{m['reverse']['mean']:.2f} | {m['improvement_mm']:+.2f} |")
    return warning, "\n".join(lines)


def serve(port, initial_case, root=REPO_ROOT / "outputs/track_b/evaluation"):
    summaries = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("*/metrics.json"))}
    if not summaries:
        raise ValueError(f"No completed evaluation caches under {root}")
    initial_case = initial_case if initial_case in summaries else next(iter(summaries))
    initial = summaries[initial_case]
    server = viser.ViserServer(host="0.0.0.0", port=port, label="Track B evaluation")
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(dark_mode=True, control_width="large", show_share_button=False)
    server.gui.main_panel.dock_right()
    gui = server.gui
    case = gui.add_dropdown("Case", list(summaries), initial_value=initial_case)
    run = gui.add_dropdown("Run", list(initial["sources"]), initial_value="sc_contact_A")
    mode = gui.add_dropdown("Segmentation", list(initial["results"]),
                            initial_value=initial["selection"]["primary"] or next(iter(initial["results"])))
    alignment = gui.add_dropdown("Registration", ["rigid", "identity"])
    controls = {name: gui.add_checkbox(name.replace("_", " ").capitalize(), name == "skin") for name in STRUCTURES}
    simulation = gui.add_checkbox("Source mesh", True)
    target = gui.add_checkbox("Post CT target", True)
    errors = gui.add_checkbox("Per-vertex errors", True)
    progress = gui.add_markdown("")
    warning = gui.add_markdown("")
    gui.add_markdown(f"Errors in mm · blue 0 · purple {SCALE_MM/2:g} · orange ≥{SCALE_MM} · grey excluded. The post CT overlay uses a simplified display mesh.")
    table = gui.add_markdown("")
    cache = SceneCache(root, summaries)
    nodes = {}

    def status(requested, displayed, error):
        current = displayed.label() if displayed else "—"
        activity = f"**Load failed.** {error}" if error else ("**Loading…**" if requested != displayed else "")
        progress.content = f"{activity}\n\nRequested **{requested.label()}**\n\nDisplayed **{current}**"

    def commit(selection, scene):
        layers, notice, metrics = scene
        with server.atomic():
            for path in nodes.keys() - layers.keys():
                nodes.pop(path)[1].remove()
            for path, (key, args, kwargs) in layers.items():
                previous = nodes.get(path)
                if previous is not None and previous[0] == key:
                    continue
                add = server.scene.add_point_cloud if path.endswith("/errors") else server.scene.add_mesh_simple
                nodes[path] = (key, add(path, *args, **kwargs))
            warning.content = notice
            table.content = metrics
            progress.content = f"Requested **{selection.label()}**\n\nDisplayed **{selection.label()}**"
        # Let Viser coalesce unsent updates for the same stable scene paths.

    worker = LatestScene(cache.prepare, commit, status)

    def request():
        summary = summaries[case.value]
        # Set case-dependent options on the event loop. Programmatic changes
        # are ignored by the callback below, including auto-corrections.
        if run.options != tuple(summary["sources"]):
            run.options = list(summary["sources"])
        if mode.options != tuple(summary["results"]):
            previous_mode = mode.value
            mode.options = list(summary["results"])
            if previous_mode not in mode.options and summary["selection"]["primary"]:
                mode.value = summary["selection"]["primary"]
        if run.value not in run.options:
            run.value = run.options[0]
        if mode.value not in mode.options:
            mode.value = summary["selection"]["primary"] or mode.options[0]
        worker.request(Selection(case.value, run.value, mode.value, alignment.value,
                                 tuple(n for n, c in controls.items() if c.value),
                                 simulation.value, target.value, errors.value))

    async def changed(event):
        if event.client_id is not None:
            request()

    def place_camera(client):
        client.camera.position = (0.65, -0.75, 0.3)
        client.camera.look_at = (0, 0, 0)
        client.camera.up_direction = (0, 0, 1)

    server.on_client_connect(place_camera)
    for control in (case, run, mode, alignment, *controls.values(), simulation, target, errors):
        control.on_update(changed)
    server.get_event_loop().call_soon_threadsafe(request)
    print(f"Evaluation viewer ready on port {port}", flush=True)
    Event().wait()
