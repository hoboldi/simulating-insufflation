"""Figures for one frame placed in the CT (r is a scripts/vision/unproject_to_ct.py FrameInCT).

overlay   the video next to the CT surface seen from the tracked camera: the alignment check
slices    axial, coronal and sagittal CT slices through the camera
scene3d   where the frame is in the body, and a close-up

Figures for DA3 depth (scripts/vision/run_depth.py):
depth_comparison   video, DA3 depth, CT depth and their ratio, on the same pixels
depth_points3d     DA3's points in the CT next to the CT surface the same pixels see
signed_distance_views  DA3's points coloured by signed distance to the CT cavity wall

Figures for a whole case (scripts/vision/reconstruct_case.py):
orthographic_views  the fused reconstruction seen from the front, the right and above, video colours
signed_distance_views  the same, coloured by signed distance to the CT cavity wall; DA3/CT depth over time
"""
import matplotlib

matplotlib.use("Agg")  # write image files, no screen needed
import matplotlib.pyplot as plt
import numpy as np

AXIS_NAMES = ["L (mm): patient's left", "P (mm): posterior", "S (mm): superior"]


def overlay(r, path):
    """Video and CT side by side, then on top of each other in two ways."""
    video = r.image / 255
    ct_view = render_ct_view(r)
    ct_view_rgb = np.stack([ct_view, ct_view, ct_view], axis=-1)
    rows, columns = np.indices(video.shape[:2])
    tiles = (rows // 16 + columns // 16) % 2 == 1
    depth_lines = np.arange(0, 300, 10)  # one line every 10 mm of depth

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].imshow(video)
    axes[0, 0].set_title("video frame (as recorded, with lens distortion)")
    axes[0, 1].imshow(ct_view, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("CT from the same camera, lit by a lamp at the camera")
    axes[1, 0].imshow(video)
    axes[1, 0].contour(np.ma.masked_invalid(r.depth_mm), levels=depth_lines, colors="yellow", linewidths=0.7)
    axes[1, 0].set_title("video + CT depth lines every 10 mm (like a hiking map)")
    axes[1, 1].imshow(np.where(tiles[..., None], ct_view_rgb, video))
    axes[1, 1].set_title("checkerboard: edges should continue across tiles")
    for ax in axes.flat:
        ax.axis("off")
    near, far = np.nanpercentile(r.depth_mm, [2, 98])
    fig.suptitle(f"clip {r.clip}, frame {r.frame}: the CT surface is {near:.0f} to {far:.0f} mm from the camera")
    save(fig, path)


def slices(r, ct, path):
    """Three CT slices through the camera position."""
    i, j, k = np.round(ct.to_voxel(r.camera)).astype(int)
    first, last = ct.origin, ct.to_ct(np.array(ct.hu.shape) - 1)
    seen = r.hits[~np.isnan(r.depth_mm)]
    # (title, slice image, horizontal axis, vertical axis); the remaining axis is the one cut across
    views = [("axial", ct.hu[:, :, k], 0, 1), ("coronal", ct.hu[:, j, :], 0, 2), ("sagittal", ct.hu[i, :, :], 1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, (title, image, a, b) in zip(axes, views):
        cut = 3 - a - b
        ax.imshow(image.T, cmap="gray", vmin=-1000, vmax=400, origin="lower",
                  extent=[first[a], last[a], first[b], last[b]])
        near_slice = np.abs(seen[:, cut] - r.camera[cut]) < 2
        ax.plot(seen[near_slice, a], seen[near_slice, b], "r.", ms=2, label="surface the frame sees")
        ax.plot([r.camera[a], r.centre[a]], [r.camera[b], r.centre[b]], "c-", label="optical axis")
        ax.plot(r.camera[a], r.camera[b], "gx", ms=10, mew=2, label="camera")
        ax.set_xlim(r.camera[a] - 100, r.camera[a] + 100)
        ax.set_ylim(r.camera[b] - 100, r.camera[b] + 100)
        ax.set_xlabel(AXIS_NAMES[a])
        ax.set_ylabel(AXIS_NAMES[b])
        ax.set_title(f"{title} slice through the camera")
    axes[0].invert_yaxis()  # axial: front of the body at the top, as radiologists show it
    axes[0].legend(loc="lower left")
    save(fig, path)


def scene3d(r, body, camera_path, path):
    """Left: the frame inside the whole body. Right: close-up of the frame and the view cone."""
    seen = ~np.isnan(r.depth_mm)
    points = r.hits[seen][::5]
    colours = r.image[seen][::5] / 255
    fig = plt.figure(figsize=(18, 9))
    titles = ["where in the body (grey: body surface, green: all camera positions)",
              "close-up: the frame's pixels on the CT surface they see"]
    for n, title in enumerate(titles):
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        if n == 0:
            ax.scatter(body[:, 0], body[:, 1], body[:, 2], s=0.5, c="grey", alpha=0.15)
            ax.scatter(camera_path[:, 0], camera_path[:, 1], camera_path[:, 2], s=1, c="green", alpha=0.3)
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=3, c=colours)
        for end in list(r.cone) + [r.centre]:  # lines from the camera to what it sees
            ax.plot([r.camera[0], end[0]], [r.camera[1], end[1]], [r.camera[2], end[2]], color="orange")
        set_equal_axes(ax, body if n == 0 else np.vstack([points, r.camera]))
        ax.set_xlabel(AXIS_NAMES[0])
        ax.set_ylabel(AXIS_NAMES[1])
        ax.set_zlabel(AXIS_NAMES[2])
        ax.set_title(title)
    save(fig, path)


def depth_comparison(image, da3_mm, ct_mm, title, path):
    """image (rows, columns, 3) uint8 and two depth grids (rows, columns) on the same pixels."""
    both = np.isfinite(da3_mm) & np.isfinite(ct_mm)
    shown = np.concatenate([da3_mm[np.isfinite(da3_mm)], ct_mm[np.isfinite(ct_mm)]])
    near, far = np.percentile(shown, [2, 98]) if len(shown) else (0, 1)
    ratio = np.where(both, da3_mm / np.where(both, ct_mm, 1), np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(24, 4.5))
    axes[0].imshow(image)
    axes[0].set_title("video frame")
    for ax, depth, name in [(axes[1], da3_mm, "DA3"), (axes[2], ct_mm, "CT (ray cast)")]:
        shown_map = ax.imshow(depth, cmap="turbo", vmin=near, vmax=far)
        ax.set_title(f"{name} depth (mm)")
        fig.colorbar(shown_map, ax=ax, fraction=0.03)
    shown_map = axes[3].imshow(ratio, cmap="coolwarm", vmin=0.5, vmax=1.5)
    axes[3].set_title("DA3 / CT (1 = same depth)")
    fig.colorbar(shown_map, ax=axes[3], fraction=0.03)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    save(fig, path)


def depth_points3d(da3_points, colours, ct_points, camera, path):
    """DA3 points (N, 3) in the CT, coloured by the video, and the CT surface (M, 3) the same
    pixels see (grey): if depth, scale and poses are right, the two clouds lie on top of each other."""
    fig = plt.figure(figsize=(18, 9))
    for n, (elevation, azimuth) in enumerate([(20, -60), (0, 0)]):
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        ax.scatter(ct_points[:, 0], ct_points[:, 1], ct_points[:, 2], s=1, c="grey", alpha=0.3, label="CT surface")
        ax.scatter(da3_points[:, 0], da3_points[:, 1], da3_points[:, 2], s=2, c=colours, label="DA3")
        ax.scatter(*camera, c="green", s=40, marker="x", label="camera")
        set_equal_axes(ax, np.vstack([da3_points, ct_points, camera[None]]))
        ax.view_init(elevation, azimuth)
        ax.set_xlabel(AXIS_NAMES[0])
        ax.set_ylabel(AXIS_NAMES[1])
        ax.set_zlabel(AXIS_NAMES[2])
        if n == 0:
            ax.legend(loc="upper left")
    save(fig, path)


def render_ct_view(r):
    """The CT surface in grey, as if the only light were a lamp at the camera (like the laparoscope's):
    bright where the surface faces the camera and is near, darker where it turns away or is far."""
    nearest = np.nanpercentile(r.depth_mm, 2)
    brightness = r.facing * nearest / r.depth_mm
    return np.nan_to_num(np.clip(brightness, 0, 1))  # nothing seen: black


def set_equal_axes(ax, points):
    """Same scale on x, y and z, so the 3D plot is not stretched."""
    low, high = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
    centre, half = (low + high) / 2, (high - low).max() / 2
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1))


# (title, horizontal axis, vertical axis, depth axis, +1 if the viewer is on the + side of it)
VIEWS = [("from the front", 0, 2, 1, -1), ("from the patient's right", 1, 2, 0, -1), ("from above", 0, 1, 2, +1)]


def render_view(points, rgb, voxel_mm, view):
    """Orthographic image of coloured points: each pixel shows the point nearest the viewer.
    Returns the image (white where empty) and its extent for imshow."""
    _, h, v, d, side = view
    lo = points[:, [h, v]].min(axis=0)
    ij = np.floor((points[:, [h, v]] - lo) / voxel_mm).astype(int)
    shape = ij.max(axis=0) + 1
    flat = ij[:, 1] * shape[0] + ij[:, 0]
    order = np.argsort(-side * points[:, d], kind="stable")  # nearest first
    _, first = np.unique(flat[order], return_index=True)
    chosen = order[first]
    image = np.ones((shape[1], shape[0], 3))
    image[ij[chosen, 1], ij[chosen, 0]] = rgb[chosen]
    extent = [lo[0], lo[0] + shape[0] * voxel_mm, lo[1], lo[1] + shape[1] * voxel_mm]
    return image, extent


def orthographic_views(points, colours, voxel_mm, title, path):
    """The fused reconstruction from three sides, in its video colours (colours: uint8)."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    for ax, view in zip(axes, VIEWS):
        image, extent = render_view(points, colours / 255.0, voxel_mm, view)
        ax.imshow(image, extent=extent, origin="lower", interpolation="nearest")
        ax.set(title=view[0], xlabel=AXIS_NAMES[view[1]], ylabel=AXIS_NAMES[view[2]])
    fig.suptitle(title)
    save(fig, path)


def signed_distance_views(points, signed_mm, voxel_mm, title, path, max_mm=20, per_frame=None,
                          comparisons=None):
    """Top: the points from three sides, coloured by signed distance to the CT cavity wall
    (blue: in the gas, too shallow; red: in tissue, too deep; grey: not measured).
    Bottom: histogram of the signed distances, and either the median per frame of a window
    (per_frame: list of mm) or the DA3/CT median depth ratio over the case (comparisons)."""
    fig = plt.figure(figsize=(20, 11))
    cmap, norm = plt.get_cmap("RdBu_r"), plt.Normalize(-max_mm, max_mm)
    rgb = np.full((len(points), 3), 0.6)
    measured = np.isfinite(signed_mm)
    rgb[measured] = cmap(norm(signed_mm[measured]))[:, :3]
    for n, view in enumerate(VIEWS):
        ax = fig.add_subplot(2, 3, n + 1)
        image, extent = render_view(points, rgb, voxel_mm, view)
        ax.imshow(image, extent=extent, origin="lower", interpolation="nearest")
        ax.set(title=view[0], xlabel=AXIS_NAMES[view[1]], ylabel=AXIS_NAMES[view[2]])
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=fig.axes, shrink=0.5,
                 label="signed distance to the CT surface (mm): < 0 in the gas, > 0 in tissue")

    ax = fig.add_subplot(2, 2, 3)
    ax.hist(np.clip(signed_mm[measured], -2 * max_mm, 2 * max_mm), bins=160, color="grey")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(float(np.median(signed_mm[measured])) if measured.any() else 0, color="tab:red", lw=1,
               label="median")
    ax.set(xlabel="signed distance to the CT surface (mm)", ylabel="points")
    ax.legend()
    ax = fig.add_subplot(2, 2, 4)
    if comparisons:
        c = [x for x in comparisons if x.get("pixels_compared")]
        ax.plot([x["time_s"] / 60 for x in c], [x["median_ratio"] for x in c], ".", label=f"{len(c)} frames")
        ax.axhline(1, color="grey", lw=0.8)
        ax.set(xlabel="case time (min)", ylabel="DA3 / CT median depth", yscale="log")
        ax.legend()
    elif per_frame is not None:
        ax.plot(np.arange(len(per_frame)), per_frame, "o-")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(xlabel="frame in the window", ylabel="median signed distance (mm)")
    fig.suptitle(title)
    save(fig, path)


def save(fig, path):
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
