"""Rough threshold-based regions, as a PLACEHOLDER until real organ segmentations exist.

This is NOT a segmentation in Bano's sense (wall / abdominal viscera / thoracic viscera).
It only separates body, air inside the body, and bone, so the viewer has something to
overlay and we get a first feeling for the data. Thresholds are our own assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .data import CTVolume

BODY_HU = -500  # assumption: tissue vs. air outside the body
AIR_HU = -900  # assumption: gas (CO2, bowel gas). Lungs mostly lie above this.
BONE_HU = 250  # assumption

LABELS = {0: "background", 1: "soft tissue", 2: "air inside body", 3: "bone", 4: "largest gas component"}
# RGBA per label for overlays
COLORS = np.array(
    [
        [0, 0, 0, 0],
        [230, 120, 90, 60],
        [60, 160, 255, 150],
        [255, 255, 255, 120],
        [40, 220, 120, 170],
    ],
    dtype=np.uint8,
)


@dataclass
class RoughRegions:
    labels: np.ndarray  # uint8, on the downsampled grid
    factor: tuple[int, int, int]  # downsampling factor per axis vs. the CT grid
    spacing: np.ndarray  # mm per voxel of the label grid
    stats: dict


def fill_body(body: np.ndarray, mode: str = "slices") -> np.ndarray:
    """Fill enclosed air (gas cavity, bowel gas, lungs) into the body mask.

    A 3D fill alone fails when the cavity touches the outside somewhere (e.g. through a
    trocar port or a thin wall below the grid resolution): then nothing is filled. So we
    also fill slice by slice along each axis and take the union. Assumption: a leak only
    opens a cavity in a few slices, not in all three orientations at once.
    """
    filled = ndimage.binary_fill_holes(body)
    if mode == "3d":  # first version (12.12.): misses a cavity that leaks to the outside
        return filled
    for axis in range(3):
        moved = np.moveaxis(body, axis, 0)
        out = np.moveaxis(filled, axis, 0)  # view into `filled`
        for i in range(moved.shape[0]):
            out[i] |= ndimage.binary_fill_holes(moved[i])
    return filled


def compute(ct: CTVolume, factor: tuple[int, int, int] = (4, 4, 3), fill: str = "slices") -> RoughRegions:
    v = ct.data[:: factor[0], :: factor[1], :: factor[2]]
    spacing = ct.spacing * np.array(factor)
    voxel_ml = float(np.prod(spacing)) / 1000.0

    tissue = v > BODY_HU
    lab, n = ndimage.label(tissue)
    if n == 0:
        raise ValueError("no tissue found")
    sizes = ndimage.sum_labels(tissue, lab, index=np.arange(1, n + 1))
    body = lab == (1 + int(np.argmax(sizes)))  # drops the table and loose objects
    tissue_only = body.copy()
    body = fill_body(body, fill)

    air = body & (v < AIR_HU)
    labels = np.zeros(v.shape, np.uint8)
    labels[body] = 1
    labels[air] = 2
    labels[body & (v > BONE_HU)] = 3

    alab, an = ndimage.label(air)
    gas_ml = 0.0
    if an:
        asizes = ndimage.sum_labels(air, alab, index=np.arange(1, an + 1))
        biggest = 1 + int(np.argmax(asizes))
        labels[alab == biggest] = 4
        gas_ml = float(asizes.max()) * voxel_ml

    stats = {
        "tissue_volume_l": float(tissue_only.sum()) * voxel_ml / 1000,
        "body_volume_l": float(body.sum()) * voxel_ml / 1000,
        "air_inside_body_l": float(air.sum()) * voxel_ml / 1000,
        "largest_gas_component_l": gas_ml / 1000,
        "n_air_components": int(an),
        "label_grid_spacing_mm": spacing.round(2).tolist(),
    }
    return RoughRegions(labels=labels, factor=factor, spacing=spacing, stats=stats)
