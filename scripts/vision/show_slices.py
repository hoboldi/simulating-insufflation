"""Look at the CT the way radiologists do: averaged slabs, a soft-tissue window, and scrolling.

Writes to outputs/porcine/ct_views/ (gitignored: it is CT data):
  axial.png, coronal.png, sagittal.png   one large view each, through the point chosen below
  axial_contact_sheet.png                24 axial slices, from the diaphragm down to the pelvis
  axial_scroll.gif                       scrolls through the belly from head to feet

Loading the CT needs about 1.5 GB of memory, so run it on a compute node:
    srun --cpus-per-task=2 --mem=8G --time=00:10:00 uv run --no-sync python scripts/vision/show_slices.py --ct <file.nrrd>
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files, no screen needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from insufflation.data.ct import CTVolume
from insufflation.paths import output_root

OUT = output_root() / "porcine" / "ct_views"  # set in main() once the CT file is known

# Where the three single views cut, as voxel numbers (defaults: through the belly).
AXIAL = 724     # 0 .. 1203, from the feet to the head
CORONAL = 317   # 0 .. 511, from the front (belly) to the back
SAGITTAL = 256  # 0 .. 511, from the patient's right to the left

SLAB = 5               # average this many neighbouring slices (5 x 0.7 mm = 3.5 mm) to reduce noise
WINDOW = (-160, 240)   # HU shown from black to white: soft tissue. For gas vs tissue use (-1000, 400)
BELLY = (253, 895)     # axial slices from the pelvis (253) to the diaphragm (895), for the sheet and GIF


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ct", required=True, help="the post-insufflation CT (.nrrd)")
    parser.add_argument("--out", help="output folder (default: outputs/porcine/ct_views/)")
    args = parser.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    ct = CTVolume(args.ct)
    OUT.mkdir(parents=True, exist_ok=True)
    save_three_views(ct)
    save_contact_sheet(ct)
    save_scroll_gif(ct)


def save_three_views(ct):
    """One large image per view. Coloured lines show where the other two views cut."""
    cut_positions = [position_mm(ct, 0, SAGITTAL), position_mm(ct, 1, CORONAL), position_mm(ct, 2, AXIAL)]
    for view, index in [("axial", AXIAL), ("coronal", CORONAL), ("sagittal", SAGITTAL)]:
        cut, h, v, _ = VIEWS[view]
        width_mm, height_mm = size_mm(ct, h), size_mm(ct, v)
        fig, ax = plt.subplots(figsize=(width_mm / 40, height_mm / 40))  # 1 inch per 40 mm
        draw_view(ax, ct, view, index)
        ax.axvline(cut_positions[h], color=LINE_COLOURS[h], lw=0.8)
        ax.axhline(cut_positions[v], color=LINE_COLOURS[v], lw=0.8)
        save(fig, OUT / f"{view}.png")


def save_contact_sheet(ct):
    """24 axial slices in a grid, from the diaphragm (top left) down to the pelvis (bottom right)."""
    indices = np.linspace(BELLY[1], BELLY[0], 24).astype(int)
    fig, axes = plt.subplots(4, 6, figsize=(24, 17))
    for ax, index in zip(axes.flat, indices):
        draw_view(ax, ct, "axial", index, short_title=True)
        ax.axis("off")
    fig.suptitle(f"axial slices, {SLAB} slices averaged each, seen from the feet with the belly at the top")
    save(fig, OUT / "axial_contact_sheet.png")


def save_scroll_gif(ct):
    """An animation that scrolls through the belly, one slab at a time, from the head to the feet."""
    font = ImageFont.load_default(size=20)
    frames = []
    for index in range(BELLY[1], BELLY[0], -SLAB):
        frame = Image.fromarray(to_grey(slab(ct, 2, index).T))  # rows: front at the top
        ImageDraw.Draw(frame).text((10, 10), f"z = {position_mm(ct, 2, index):.0f} mm", fill=255, font=font)
        frames.append(frame)
    frames[0].save(OUT / "axial_scroll.gif", save_all=True, append_images=frames[1:], duration=120, loop=0)


# --- Small helpers -------------------------------------------------------------------------------------

# For each view: (axis it cuts across, horizontal axis, vertical axis, where you look from).
# Axes: 0 = x (patient's right -> left), 1 = y (front -> back), 2 = z (feet -> head).
VIEWS = {"axial": (2, 0, 1, "seen from the feet, belly at the top"),
         "coronal": (1, 0, 2, "seen from the front"),
         "sagittal": (0, 1, 2, "seen from the side, belly on the left")}
AXIS_LABELS = ["x (mm): patient's right <-> left", "y (mm): front <-> back", "z (mm): feet <-> head"]
LINE_COLOURS = ["orange", "cyan", "magenta"]  # lines marking the sagittal, coronal and axial cuts


def draw_view(ax, ct, view, index, short_title=False):
    """Draw one slab of the CT with mm axes."""
    cut, h, v, seen_from = VIEWS[view]
    image = to_grey(slab(ct, cut, index).T)  # rows follow the vertical axis, columns the horizontal one
    first, last = ct.origin, ct.to_ct(np.array(ct.hu.shape) - 1)
    if view == "axial":  # front of the body at the top
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, extent=[first[h], last[h], last[v], first[v]])
    else:                # head at the top
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, origin="lower", extent=[first[h], last[h], first[v], last[v]])
    where = f"{'xyz'[cut]} = {position_mm(ct, cut, index):.0f} mm"
    ax.set_title(where if short_title else f"{view}, slice {index} ({where}), {seen_from}")
    ax.set_xlabel(AXIS_LABELS[h])
    ax.set_ylabel(AXIS_LABELS[v])


def slab(ct, axis, index):
    """Average SLAB neighbouring slices around `index` along `axis`: less noise, same sharp edges."""
    first = max(index - SLAB // 2, 0)
    last = min(index + SLAB // 2 + 1, ct.hu.shape[axis])
    if axis == 0:
        slices = ct.hu[first:last, :, :]
    elif axis == 1:
        slices = ct.hu[:, first:last, :]
    else:
        slices = ct.hu[:, :, first:last]
    return slices.mean(axis=axis)


def to_grey(image):
    """HU -> grey values 0..255 through the window: WINDOW[0] and below black, WINDOW[1] and above white."""
    low, high = WINDOW
    return (np.clip((image - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def position_mm(ct, axis, index):
    return ct.origin[axis] + index * ct.spacing[axis]


def size_mm(ct, axis):
    return ct.hu.shape[axis] * ct.spacing[axis]


def save(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
