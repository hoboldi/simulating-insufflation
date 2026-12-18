"""Check (and if needed set) the scale of monocular depth against a reference depth.

On the porcine cases DA3's scale comes from the tracked poses (vision/depth/mono.py). The CT gives
an independent reference: casting the same pixel's ray through the post-insufflation CT gives the
depth of the first tissue (data/ct.py: cast_rays). ``compare_depths`` says how well the two agree;
``scale_to`` is the "oracle" scale that makes them agree best, an upper bound for what the poses
can give. Human cases have no CT during surgery: there the reference is the stereo depth.
"""
import numpy as np


def compare_depths(predicted, reference):
    """How well predicted depths agree with reference depths (same pixels, same units, mm).

    Only pixels where both are finite and positive count. ``median_ratio`` is the scale error
    (1 = right scale); ``abs_rel`` and ``median_abs_error_mm`` are after nothing is rescaled;
    ``abs_rel_after_scaling`` is the shape error left once the scale is fixed with ``scale_to``.
    """
    predicted = np.asarray(predicted, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    both = np.isfinite(predicted) & np.isfinite(reference) & (predicted > 0) & (reference > 0)
    seen = np.isfinite(reference) & (reference > 0)
    if not both.any():
        return {"pixels_compared": 0}
    p, r = predicted[both], reference[both]
    ratio = np.median(p / r)
    return {
        "pixels_compared": int(both.sum()),
        "share_of_reference_compared": round(float(both.sum() / max(seen.sum(), 1)), 3),
        "median_ratio": round(float(ratio), 3),
        "abs_rel": round(float(np.median(np.abs(p - r) / r)), 3),
        "median_abs_error_mm": round(float(np.median(np.abs(p - r))), 2),
        "abs_rel_after_scaling": round(float(np.median(np.abs(p / ratio - r) / r)), 3),
        "median_depth_mm": round(float(np.median(p)), 1),
        "median_reference_mm": round(float(np.median(r)), 1),
    }


def scale_to(predicted, reference):
    """The factor that makes predicted depths agree best with reference ones (median of ratios)."""
    predicted = np.asarray(predicted, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    both = np.isfinite(predicted) & np.isfinite(reference) & (predicted > 0) & (reference > 0)
    return float(np.median(reference[both] / predicted[both]))

