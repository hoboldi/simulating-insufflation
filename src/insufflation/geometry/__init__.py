"""Camera models and coordinate frames.

Conventions (use these everywhere):
- Units are millimetres, as in the CT.
- ``T_a_b`` is a 4x4 rigid transform that maps points from frame ``b`` into frame ``a``:
  ``p_a = T_a_b @ p_b``. Chain as ``T_ct_cam = T_ct_tracker @ T_tracker_marker @ T_marker_cam``.
- Frames: ``ct`` (CT world, mm), ``tracker``, ``marker`` (on the scope), ``cam`` (OpenCV: x right,
  y down, z forward).
"""
