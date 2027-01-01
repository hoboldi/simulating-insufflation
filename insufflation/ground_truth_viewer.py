"""Review provisional post-CT masks without treating them as accepted evaluation inputs."""
import json
import threading

import numpy as np
from scipy import ndimage

from .data import REPO_ROOT

COLORS = {"skin": (255, 171, 45), "inner_wall": (180, 122, 255),
          "abdominal_viscera": (100, 233, 124), "gas": (22, 220, 244)}
GUIDES = {"Off": (), "Wall": (24,), "Diaphragm": (23,), "Kidneys": (28, 29), "Labelled organs only": tuple(range(25, 31))}


def mask_plane(mask, stride, axis, index, shape):
    """Nearest physical neighbour on the index-zero anchored working grid."""
    ijk = [np.minimum((np.arange(n) + s // 2) // s, m - 1)
           for s, n, m in zip(stride, shape, mask.shape)]
    k = ijk.pop(axis)[index]
    indices = list(np.ix_(*ijk))
    indices.insert(axis, k)
    return mask[tuple(indices)]


def add_ground_truth(server, tabs, state, source="initial"):
    from .viewer import PLANES, WINDOWS, aspect_fix, radiological_2d, take_slice, window

    ct = state["data"]["post"]["ct"]
    seg = state["seg"]["segs"].get("post") if state["seg"] else None
    case = state["case"].case_id
    folder = REPO_ROOT / "outputs/track_b/ground_truth" / case
    if source != "initial":
        folder = folder / source
    report = json.loads((folder / "qc.json").read_text())
    if report.get("mode", "initial") != source:
        raise ValueError("Mismatched candidate provenance")
    grid = report["grid"]
    if (case != report["case"] or ct.name != grid["series"] or list(ct.data.shape) != grid["shape"]
            or not np.allclose(ct.affine, grid["affine"])):
        raise ValueError("Candidate CT mismatch")
    with np.load(folder / "candidate_masks.npz", allow_pickle=False) as z:
        stride = z["stride"]
        if not np.allclose(z["origin"], ct.origin) or not np.allclose(z["spacing"], ct.spacing * stride):
            raise ValueError("Candidate grid mismatch")
        masks = {key: z[key] for key in COLORS if key in z}
    comparison = None
    variants = {"Refined" if source == "refined" else "Current": (folder, masks, report)}
    if source == "refined":
        comparison = json.loads((folder / "comparison.json").read_text())
        previous = folder.parent / "nninteractive"
        original = json.loads((previous / "qc.json").read_text())
        if original["grid"] != grid or original["case"] != case or original["stride"] != report["stride"]:
            raise ValueError("Original and refined grids differ")
        with np.load(previous / "candidate_masks.npz") as z:
            variants["Original"] = previous, {k: z[k] for k in COLORS}, original
    audit = None
    if source == "nninteractive" and (folder.parent / "review_sites.json").exists():
        audit = json.loads((folder.parent / "review_sites.json").read_text())
        previous = folder.parent / "fallback"
        fallback = json.loads((previous / "qc.json").read_text())
        if audit["case"] != case or fallback["grid"] != grid or fallback["stride"] != report["stride"]:
            raise ValueError("Fallback grid mismatch")
        with np.load(previous / "candidate_masks.npz") as z:
            variants = {"nnInteractive": variants["Current"],
                        "Fallback": (previous, {k: z[k] for k in COLORS}, fallback)}
    reference = None
    if source != "initial":
        with np.load(REPO_ROOT / "outputs/track_b/compartment" / case / "work.npz") as work:
            reference = work["reference"]
            if not np.array_equal(work["stride"], stride) or reference.shape != masks["skin"].shape:
                raise ValueError("Reference grid mismatch")
    gui = server.gui
    shown, meshes, sliders, images = {}, {}, {}, {}
    lock = threading.RLock()
    with tabs.add_tab("Ground truth"):
        select = gui.add_dropdown("Candidate", list(variants), initial_value=next(iter(variants)),
                                  visible=len(variants) > 1)
        provenance = gui.add_markdown("")
        gui.add_markdown("Orange skin · violet compartment · green viscera · cyan gas · pink manual guide. "
                         "Check lung, bowel loops, posterior wall and pelvic cutoff.")
        delta = gui.add_checkbox("Show removed voxels in red", False, visible=comparison is not None)
        for name in COLORS:
            if name not in masks:
                gui.add_markdown(f"**Missing {name}**")
                continue
            shown[name] = gui.add_checkbox(f"Show {name} candidate", True)
        for version, (directory, group, _) in variants.items():
            with np.load(directory / "preview_post.npz", allow_pickle=False) as preview:
                for name in group:
                    meshes[version, name] = server.scene.add_mesh_simple(
                        f"/ground_truth/{version}/{name}", preview[name + "_v"] * .001, preview[name + "_f"],
                        color=COLORS[name], opacity=.30, side="double", visible=version == select.value)
        if audit:
            gui.add_markdown("**No manual organ labels · anatomical review pending.** Both variants share annotation guidance. "
                             "Check roll, posterior muscle, diaphragm, kidneys, gas and the abdominal opening. "
                             "Review sites are heuristic. Switching variants keeps your slice.")
        if comparison or audit:
            sites = (comparison or audit)["sites"]
            dest = gui.add_dropdown("Review site", list(sites), initial_value=next(iter(sites)))
            goto = gui.add_button("Jump to review site")
        if comparison:
            stats = ["**Anatomical checks · % of sampled label inside viscera**",
                     "|Region|Original|Refined|", "|---|---:|---:|"]
            for key in ("wall", "posterior_wall", "diaphragm", "skeletal", "right_kidney", "left_kidney"):
                row = [comparison[k][key]["label_pct"] for k in ("original", "refined")]
                stats.append(f"|{key}|{row[0]:.2f}|{row[1]:.2f}|")
            gui.add_markdown("\n".join(stats))
        three = gui.add_checkbox("3D previews", True)
        opacity = gui.add_slider("Surface opacity", .05, 1., .05, .30)
        alpha = gui.add_slider("Mask opacity", 0., 1., .05, .85)
        outline = gui.add_checkbox("Outlines only", True)
        guide = gui.add_dropdown("Manual guide", list(GUIDES), initial_value="Off", disabled=seg is None)
        preset = gui.add_dropdown("Post window", list(WINDOWS), initial_value="abdomen wide")
        centre = np.array(ct.data.shape) // 2
        if "gas" in masks:
            centre = np.rint(ndimage.center_of_mass(masks["gas"]) * stride).astype(int)
        prior = gui.add_checkbox("Track A abdo outline (white)", False, visible=reference is not None)
        cross = gui.add_checkbox("Point crosshairs", False)
        position = gui.add_markdown("")
        for name, plane in PLANES.items():
            axis = plane["axis"]
            sliders[name] = gui.add_slider(name.title(), 0, ct.data.shape[axis] - 1, 1, int(centre[axis]))
            images[name] = gui.add_image(np.zeros((8, 8, 3), np.uint8), label=name, format="png")
        if comparison or audit:
            @goto.on_click
            def go(_):
                point = sites[dest.value]
                for name, plane in PLANES.items():
                    sliders[name].value = int(point[plane["axis"]])
                cross.value = True
                guide.value = ("Diaphragm" if "diaphragm" in dest.value else
                               "Wall" if "wall" in dest.value.lower() else "Off")

        if source != "initial" and not comparison and not audit:
            prompt_path = REPO_ROOT / "outputs/track_b/compartment" / case / "human_points.json"
            with gui.add_folder("Visceral block corrections"):
                gui.add_markdown("Place the crosshairs on one voxel using all three sliders. "
                                 "Save points for the next GPU run. The current masks stay unchanged.")
                jump = gui.add_button("Find wall overlap from label audit")
                positive = gui.add_button("Include in viscera")
                negative = gui.add_button("Exclude from viscera")
                undo = gui.add_button("Undo last saved point")
                status = gui.add_markdown("")

            def save_point(value):
                with lock:
                    points = json.loads(prompt_path.read_text()) if prompt_path.exists() else []
                    if value is None:
                        if not points:
                            return
                        points.pop()
                    else:
                        if not cross.value:
                            status.content = "Enable point crosshairs first."
                            return
                        ijk = cursor()
                        with np.load(prompt_path.parent / "work.npz") as work:
                            offset = work["offset"]
                        crop = np.load(prompt_path.parent / "post_crop.npy", mmap_mode="r")
                        if any(not 0 <= i - o < n for i, o, n in zip(ijk, offset, crop.shape)):
                            status.content = "Outside the model crop."
                            return
                        points.append(dict(type="point", ijk=ijk, positive=value, source="human"))
                    tmp = prompt_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(points, indent=2) + "\n")
                    tmp.replace(prompt_path)
                    status.content = f"Saved {len(points)} points. Rerun inference to apply."

            @jump.on_click
            def jump_to_wall(_):
                audit = folder / "label_checks.json"
                if not audit.exists():
                    status.content = "No label audit yet."
                    return
                point = json.loads(audit.read_text()).get("24", {}).get("inspect_native_ijk")
                if not point:
                    status.content = "No wall overlap reported."
                    return
                for name, plane in PLANES.items():
                    sliders[name].value = int(point[plane["axis"]])
                guide.value = "Wall"
                cross.value = True
                status.content = "Inspect the overlap. No prompt has been saved."

            positive.on_click(lambda _: save_point(True))
            negative.on_click(lambda _: save_point(False))
            undo.on_click(lambda _: save_point(None))
        mesh_info = gui.add_markdown("")

    def cursor():
        return [int(sliders[name].value) for name in ("sagittal", "coronal", "axial")]

    def refresh(event=None):
        with lock:
            ijk = cursor()
            position.content = f"Post CT voxel [i, j, k] = {ijk}"
            _, current, active = variants[select.value]
            if event is None or event.target is select:
                provenance.content = "**Provisional · native post CT**  \n" + active.get("source", "Track B threshold candidates")
                lines = ["**Native post previews** · simplified. Artificial caps require exclusion.",
                         "|Candidate|Parts|Closed|Cut faces|", "|---|---:|---|---:|"]
                for key, q in active["qc"].items():
                    lines.append(f"|{key}|{q['components']}|{q['watertight']}|{q['cut_faces']}|")
                mesh_info.content = "\n".join(lines)
            for (version, key), mesh in meshes.items():
                mesh.visible = version == select.value and three.value and shown[key].value
                mesh.opacity = opacity.value
            if event and event.target in (three, opacity):
                return
            for name, plane in PLANES.items():
                if not cross.value and event and event.target in sliders.values() and event.target is not sliders[name]:
                    continue
                axis, i = plane["axis"], sliders[name].value
                gray = window(take_slice(ct.data, axis, i), *WINDOWS[preset.value])
                rgb = np.repeat(gray[..., None], 3, axis=2)
                layers = [(mask_plane(m, stride, axis, i, ct.data.shape), COLORS[key])
                          for key, m in current.items() if shown[key].value]
                if seg is not None and GUIDES[guide.value]:
                    manual = np.zeros_like(gray, dtype=bool)
                    for layer in seg.layers:
                        manual |= np.isin(take_slice(layer, axis, i), GUIDES[guide.value])
                    layers.append((manual, (255, 68, 160)))
                for mask, color in layers:
                    if outline.value:
                        mask = mask & ~ndimage.binary_erosion(mask, iterations=2)
                    rgb[mask] = (1 - alpha.value) * rgb[mask] + alpha.value * np.array(color)
                if prior.value and reference is not None:
                    m = mask_plane(reference, stride, axis, i, ct.data.shape)
                    rgb[m & ~ndimage.binary_erosion(m)] = 255
                if delta.value and comparison:
                    for key in ("skin", "abdominal_viscera", "inner_wall"):
                        if shown[key].value:
                            before, after = [mask_plane(variants[v][1][key], stride, axis, i, ct.data.shape)
                                             for v in ("Original", "Refined")]
                            rgb[before & ~after] = (255, 40, 35)
                if cross.value:
                    x, y = ijk[plane["u"]], ijk[plane["v"]]
                    rgb[x, ::2] = 255
                    rgb[::2, y] = 255
                    rgb[x, y] = (255, 70, 40)
                images[name].image = aspect_fix(radiological_2d(name, rgb), ct.spacing[plane["v"]],
                                                ct.spacing[plane["u"]])

    for control in (select, delta, *shown.values(), three, opacity, alpha, outline, guide, preset, prior, cross, *sliders.values()):
        control.on_update(refresh)
    refresh()
