"""Choose windows of video frames to run multi-view depth (DA3) on.

A window is ``views`` frames of one clip, ``step`` frames apart, all tracked. DA3 gets its scale
from how the tracked camera moved within the window (vision/depth/mono.py), so a useful window has
the camera move clearly (tens of mm), but not so far that the frames stop seeing the same tissue.
``find_windows`` picks such windows; ``window_around`` builds one around a frame you choose.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Window:
    clip: int
    frames: np.ndarray       # (views,) video frame numbers within the clip
    rows: np.ndarray         # (views,) tracking rows that belong to them (lag included)
    cam_to_ct: np.ndarray    # (views, 4, 4) camera -> CT poses, mm
    baseline_mm: float       # size of the box around the camera positions (its diagonal)

    @property
    def centre(self):
        """Index (into frames) of the middle frame."""
        return len(self.frames) // 2

    @property
    def name(self):
        return f"clip{self.clip:04d}_f{self.frames[self.centre]:06d}"


def window_around(case, clip, frame, views, step):
    """The window of ``views`` frames ``step`` apart centred on ``frame``, or None if any of its
    frames is not tracked."""
    frames = frame + (np.arange(views) - views // 2) * step
    rows = [case.row_of_video_frame(clip, f) for f in frames]
    if any(r is None or not case.tracked[r] for r in rows):
        return None
    return make_window(case, clip, frames, np.array(rows))


def find_windows(case, views, step, count, min_baseline_mm=20, max_baseline_mm=80):
    """Up to ``count`` windows whose camera moved between min and max baseline, spread over the
    clips: the best window of each clip first (the one moving closest to the middle of the
    range), then the second best of each clip, and so on. Windows do not overlap."""
    target = (min_baseline_mm + max_baseline_mm) / 2
    per_clip = []
    for clip in np.unique(case.clip_id):
        candidates = []
        for window in windows_of_clip(case, clip, views, step):
            if min_baseline_mm <= window.baseline_mm <= max_baseline_mm:
                candidates.append(window)
        candidates.sort(key=lambda w: abs(w.baseline_mm - target))
        chosen = []
        for window in candidates:  # best first, skip windows that overlap a chosen one
            if all(abs(window.frames[0] - c.frames[0]) >= views * step for c in chosen):
                chosen.append(window)
        per_clip.append(chosen)

    picked = []
    for rank in range(max((len(c) for c in per_clip), default=0)):
        for chosen in per_clip:
            if rank < len(chosen) and len(picked) < count:
                picked.append(chosen[rank])
    return picked


def tracked_video_frames(case, clip):
    """{video frame: tracking row} for every tracked video frame of one clip (lag included)."""
    in_clip = np.flatnonzero(case.clip_id == clip)
    # video frame f uses tracking frame f - lag; video frames beyond the clip's end don't exist
    n_frames = int(case.frame_in_clip[in_clip].max()) + 1 if len(in_clip) else 0
    return {int(case.frame_in_clip[r]) + case.lag_frames: int(r) for r in in_clip
            if case.tracked[r] and int(case.frame_in_clip[r]) + case.lag_frames < n_frames}


def windows_of_clip(case, clip, views, step):
    """All complete windows of one clip, starting every half window."""
    row_of_frame = tracked_video_frames(case, clip)
    if not row_of_frame:
        return []
    first, last = min(row_of_frame), max(row_of_frame)
    length = (views - 1) * step
    for start in range(first, last - length + 1, max(1, length // 2)):
        frames = start + np.arange(views) * step
        rows = [row_of_frame.get(int(f)) for f in frames]
        if all(r is not None for r in rows):
            yield make_window(case, clip, frames, np.array(rows))


def make_window(case, clip, frames, rows):
    cam_to_ct = case.camera_to_ct_matrices(rows)
    baseline = float(np.linalg.norm(np.ptp(cam_to_ct[:, :3, 3], axis=0)))
    return Window(int(clip), np.asarray(frames, dtype=int), rows, cam_to_ct, baseline)


# --- Every frame of a case: blocks of interleaved chunks ----------------------------------------
#
# DA3 needs the camera to move within a chunk to get its scale from the tracking. 16 consecutive
# frames at 50 fps span 0.3 s and the camera often moves only a few mm. A chunk of 16 frames 5 apart
# spans 1.5 s instead; 5 such chunks, shifted by one frame each, cover every frame once. Those 5
# chunks make one block: 80 consecutive frames, read from the video in one go.

def chunk_blocks(frames, size=16, spacing=5, min_size=4):
    """Split tracked video frames (sorted, one clip) into blocks of interleaved chunks.

    Returns a list of blocks; a block is a list of chunks, each an array of frame numbers.
    Every frame is in exactly one chunk. Runs of consecutive frames (a gap = untracked frames) are
    blocked separately. A run's short tail joins the block before it; a run shorter than
    spacing * min_size uses a smaller spacing, so its chunks still have min_size frames if it can.
    """
    frames = np.asarray(frames, dtype=int)
    if len(frames) == 0:
        return []
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    blocks = []
    for run in np.split(frames, breaks):
        length = size * spacing
        cuts = list(range(0, len(run), length))
        if len(cuts) > 1 and len(run) - cuts[-1] < spacing * min_size:
            cuts.pop()  # the short tail joins the block before it
        for start, end in zip(cuts, cuts[1:] + [len(run)]):
            block = run[start:end]
            step = spacing if len(block) >= spacing * min_size else max(1, len(block) // min_size)
            blocks.append([block[phase::step] for phase in range(min(step, len(block)))])
    return blocks
