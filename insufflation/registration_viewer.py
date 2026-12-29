"""Pig-independent registration review in the Phase 0 viser scene."""
import json
import threading

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .data import REPO_ROOT
from .registration import apply, sample


def paired_slice(pre, post, t, axis, index, max_side=640):
    """Sample both CTs on one physical pre plane at display resolution only."""
    u, v = [d for d in range(3) if d != axis]
    lengths = (np.array(pre.data.shape) - 1) * pre.spacing
    scale = min(1 / min(pre.spacing), (max_side - 1) / max(lengths[u], lengths[v]))
    coords = np.empty((3, round(lengths[v] * scale) + 1, round(lengths[u] * scale) + 1))
    coords[axis] = index
    coords[u] = np.linspace(0, pre.data.shape[u] - 1, coords.shape[2])
    rows = np.linspace(0, pre.data.shape[v] - 1, coords.shape[1])
    coords[v] = (rows if axis == 2 else rows[::-1])[:, None]
    # Pull from native post voxels, including origin and anisotropic spacing.
    m = np.linalg.inv(t @ post.affine) @ pre.affine
    q = np.einsum("ij,jhw->ihw", m[:3, :3], coords) + m[:3, 3, None, None]
    return tuple(ndimage.map_coordinates(ct.data, c, order=1, cval=-1024, output=np.float32)
                 for ct, c in ((pre, coords), (post, q)))


def summary(report):
    fit = report["fit"]
    lines = ["**Pending anatomical review** · ICP " + ("converged" if fit["converged"] else "iteration limit"),
             "Post → pre nearest distances (mm), no trimming",
             "|Region|State|Mean|Median|P95|", "|---|---|---:|---:|---:|"]
    for region, phases in report["residuals_mm"].items():
        for phase, values in phases.items():
            d = values["forward"]
            lines.append(f"|{region}|{phase}|{d['mean']:.2f}|{d['median']:.2f}|{d['p95']:.2f}|")
    lines += ["", "ICP iterations and final mean update per level (mm)"]
    for level in fit["levels"]:
        lines.append(f"- {level['iterations']} iterations, {level['history'][-1]['update_mm']:.5f} mm")
    lines += ["", "Post → pre LPS mm", "```", np.array2string(np.array(report["T_post_to_pre"]),
              precision=5, suppress_small=True), "```"]
    return "\n".join(lines)


def add_registration(server, tabs, state, planes, windows, window):
    case = state["case"].case_id
    folder = REPO_ROOT / "outputs/track_b/registration" / case
    report = json.loads((folder / "registration.json").read_text())
    t = np.array(report["T_post_to_pre"])
    with np.load(folder / "selection.npz", allow_pickle=False) as data:
        if report["case"] != case or not np.array_equal(data["T_post_to_pre"], t):
            raise ValueError("Mismatched registration files")
        points = {k: data[k] for k in data.files if k != "T_post_to_pre"}
    pre, post = (state["data"][phase]["ct"] for phase in ("pre", "post"))
    for phase, ct in (("pre", pre), ("post", post)):
        grid = report["grids"][phase]
        if list(ct.data.shape) != grid["shape"] or not np.allclose(ct.affine, grid["affine"]) or ct.name != grid["series"]:
            raise ValueError("Registration CT grid or series changed")
    gui = server.gui
    handles, enabled, sliders, images = {}, {}, {}, {}
    lock = threading.RLock()
    tab = tabs.add_tab("Registration")
    with tab:
        gui.add_markdown(f"**{case}** · Switch cases in Viewer → Fall. Disable Register post for identity.")
        gui.add_markdown("**Pre red · post cyan** · aligned edges appear grey at equal opacity. "
                         "Phase 0 layers stay in scanner space. Inspect vertebral levels and both iliac wings.")
        registered = gui.add_checkbox("Register post", True)
        alpha = gui.add_slider("Post opacity", 0., 1., .05, .5)
        preset = gui.add_dropdown("CT window", list(windows), initial_value="bone")
        for region in ("spine", "pelvis"):
            enabled[region] = gui.add_checkbox("3D " + region + (" (held out)" if region == "pelvis" else " (fit)"), True)
            for phase, color in (("pre", (255, 75, 65)), ("post", (55, 215, 255))):
                p = sample(points[f"{phase}_{region}"], 60000)
                handles[phase, region] = server.scene.add_point_cloud(
                    f"/registration/{region}/{phase}", (p * .001).astype(np.float32), color,
                    point_size=.0016, point_shape="circle")
        mark = gui.add_checkbox("Mark selected anatomy on slices", False)
        gui.add_markdown("Slice marks · pre green, post gold. Use the 3D toggles to isolate a region.")
        indices = {}
        for active in (False, True):
            for key, pts in points.items():
                p = apply(t, pts) if active and key.startswith("post_") else pts
                indices[active, key] = pre.lps_to_index(p)
        focus = gui.add_button("Jump to pelvic candidates")
        start = np.rint(pre.lps_to_index(np.median(points["pre_spine"], axis=0))).astype(int)
        for name, plane in planes.items():
            axis = plane["axis"]
            sliders[name] = gui.add_slider(name.title(), 0, int(pre.data.shape[axis]) - 1, 1, int(start[axis]))
            images[name] = gui.add_image(np.zeros((8, 8, 3), np.uint8), label=name, format="png")
        gui.add_markdown(summary(report))

    @focus.on_click
    def jump(_):
        p = points["pre_pelvis"]
        idx = pre.lps_to_index(np.median(p[p[:, 0] > np.median(p[:, 0])], axis=0))
        for name, plane in planes.items():
            sliders[name].value = int(round(idx[plane["axis"]]))

    def refresh(event=None):
        with lock:
            if tab.removed:
                return
            transform = t if registered.value else np.eye(4)
            for (phase, region), handle in handles.items():
                handle.visible = enabled[region].value
                if phase == "post":
                    handle.position = transform[:3, 3] * .001
                    handle.wxyz = Rotation.from_matrix(transform[:3, :3]).as_quat(scalar_first=True)
            for name, plane in planes.items():
                if event and event.target in sliders.values() and event.target is not sliders[name]:
                    continue
                pair = paired_slice(pre, post, transform, plane["axis"], sliders[name].value)
                a, b = [window(x, *windows[preset.value]).astype(float) for x in pair]
                w = alpha.value
                # Complementary colours at 50%, grayscale when viewing either scan alone.
                common = a * (1 - w) + b * w
                diff = min(w, 1 - w) * (a - b)
                rgb = np.stack([common + diff, common - diff, common - diff], -1).astype(np.uint8)

                if mark.value:
                    for region, show in enabled.items():
                        if show.value:
                            for ph, color in (("pre", [80, 255, 90]), ("post", [255, 195, 10])):
                                draw_selection(rgb, indices[registered.value, f"{ph}_{region}"],
                                               pre, plane, sliders[name].value, color)
                images[name].image = rgb

    for control in (registered, alpha, preset, mark, *enabled.values(), *sliders.values()):
        control.on_update(refresh)
    refresh()

    def remove():
        with lock:
            tab.remove()
            for handle in handles.values():
                handle.remove()

    return remove


def draw_selection(rgb, ijk, pre, plane, index, color):
    """Project points within 1.5 mm of the displayed pre-CT plane."""
    axis, u, v = (plane[k] for k in ("axis", "u", "v"))
    pts = ijk[np.abs(ijk[:, axis] - index) * pre.spacing[axis] <= 1.5]
    xy = pts[:, [u, v]] / (np.array(pre.data.shape)[[u, v]] - 1)
    if axis != 2:
        xy[:, 1] = 1 - xy[:, 1]
    xy = xy[((xy >= 0) & (xy <= 1)).all(axis=1)]
    x, y = np.rint(xy * (np.array(rgb.shape[1::-1]) - 1)).astype(int).T
    rgb[y, x] = color
