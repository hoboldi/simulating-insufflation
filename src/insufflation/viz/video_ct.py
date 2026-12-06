"""Figures for one frame placed in the CT (r is a scripts/vision/unproject_to_ct.py FrameInCT).

overlay   the video next to the CT surface seen from the tracked camera: the alignment check
slices    axial, coronal and sagittal CT slices through the camera
scene3d   where the frame is in the body, and a close-up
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


def save(fig, path):
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
