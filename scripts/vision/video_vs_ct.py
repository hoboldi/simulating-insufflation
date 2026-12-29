"""A movie: the laparoscope video next to the CT seen from the tracked camera, frame after frame.

The CT side is drawn like overlay.png ("lit by a lamp at the camera"), from each frame's own pose, with
the same rays as unproject_to_ct.py. What to look for: when the camera moves, both sides should move
together, in the same direction, at the same moment, and things should grow on both sides when the
camera moves in. That tests the poses and their timing even where the organs no longer look like the CT
(bowel moves, and loops pressed together are one smooth blob in the CT).

The white cross marks the same pixel on both sides (the middle of the round image).

Loads the 1.3 GB CT and casts a ray every --stride pixels for every frame, so run it through Slurm:
    CASE_DIR=<path to the <case>_training folder> sbatch cluster/slurm/video_vs_ct.sbatch --run 16:0:294
    ... --run 37 --every 2      # the whole clip 37, every 2nd frame: at the default 25 fps that is real time
"""
import argparse
import json
import re
import time
from pathlib import Path

import cv2
import h5py
import imageio_ffmpeg
import numpy as np

from insufflation.data.cases import AtlasCase
from insufflation.data.ct import CTVolume
from insufflation.paths import output_root
from unproject_to_ct import cast_rays  # same folder: the CT side uses exactly the overlay's rays

NEAR_MM = 25  # surfaces this close or closer are drawn at full brightness; farther ones fade


def main():
    args = parse_args()
    case = AtlasCase(args.case)
    ct = CTVolume(case.ct_path)
    out = Path(args.out) if args.out else output_root() / "porcine" / case.folder.name / "video_vs_ct"
    out.mkdir(parents=True, exist_ok=True)

    # The pixels that get a ray: a grid inside the round endoscope image.
    height, width = case.camera.mask.shape
    u, v = np.meshgrid(np.arange(0, width, args.stride), np.arange(0, height, args.stride))
    in_image = case.camera.mask[v, u] > 0
    pixels = np.column_stack([u[in_image], v[in_image]])
    panel = (round(width * args.scale) // 2 * 2, round(height * args.scale) // 2 * 2)  # (w, h), even for the codec
    cu, cv, _ = case.camera.image_circle()
    cross = (round(cu * panel[0] / width), round(cv * panel[1] / height))

    with h5py.File(case.h5_path, "r") as h5:
        clips = json.loads(h5.attrs["clips"])
    start_s = {int(re.search(r"(\d+)\.mp4$", c["path"]).group(1)): float(c["case_start_s"]) for c in clips}

    for text in args.run:
        parts = [int(x) for x in text.split(":")]
        clip = parts[0]
        # "clip" alone = the whole clip
        first, last = (parts[1], parts[2]) if len(parts) == 3 else (0, int(np.sum(case.clip_id == clip)) - 1)
        every = f"_every{args.every}" if args.every > 1 else ""
        path = out / f"clip{clip:04d}_f{first:06d}-{last:06d}{every}.mp4"
        render_run(case, ct, clip, first, last, args.every, start_s[clip], pixels, in_image, panel, cross, args.fps, path)


def render_run(case, ct, clip, first, last, every, clip_start_s, pixels, in_image, panel, cross, fps, path):
    bar = 36  # pixels of caption above the two panels
    writer = Mp4Writer(path, (2 * panel[0], panel[1] + bar), fps)
    video = cv2.VideoCapture(str(case.clip_path(clip)))
    video.set(cv2.CAP_PROP_POS_FRAMES, first)  # lands exactly on `first` for these clips (seek check)
    started, untracked, rendered = time.time(), 0, 0

    for frame in range(first, last + 1):
        if (frame - first) % every:
            video.grab()  # skipped frame: decode only, nothing to draw
            continue
        ok, bgr = video.read()
        if not ok:
            print(f"clip {clip}: video ends before frame {frame}")
            break
        rendered += 1
        poses = case.poses(clip, frame)  # the tracking sample lag_frames earlier, as in unproject_to_ct.py
        if poses is None:
            untracked += 1
            ct_view = np.zeros(in_image.shape)
        else:
            _, depth, facing = cast_rays(case.camera, ct, poses, pixels)
            ct_view = np.zeros(in_image.shape)
            ct_view[in_image] = np.nan_to_num(facing * np.clip(NEAR_MM / depth, 0, 1))  # nothing hit: black

        left = cv2.resize(bgr, panel, interpolation=cv2.INTER_AREA)
        right = cv2.resize((ct_view * 255).astype(np.uint8), panel, interpolation=cv2.INTER_LINEAR)
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
        for image in (left, right):
            cv2.drawMarker(image, cross, (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
        caption = np.zeros((bar, 2 * panel[0], 3), np.uint8)
        put(caption, f"video   clip {clip}  frame {frame}   {mmss(clip_start_s + frame / 50)} into the case", 10)
        put(caption, "CT from the tracked pose" if poses is not None else "CT: no tracked pose for this frame",
            panel[0] + 10)
        writer.write(np.vstack([caption, np.hstack([left, right])]))

        if rendered % 250 == 0:
            total = (last - first) // every + 1
            print(f"clip {clip}: {rendered} of {total} frames drawn, {(time.time() - started) / rendered:.2f} s per frame",
                  flush=True)

    video.release()
    writer.close()
    print(f"wrote {path} ({rendered} frames drawn, {untracked} without a tracked pose), {time.time() - started:.0f} s",
          flush=True)


def mmss(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


class Mp4Writer:
    """H.264 .mp4, through the ffmpeg that imageio-ffmpeg ships (this OpenCV cannot write H.264).
    H.264 plays in VS Code's video preview, PowerPoint and browsers; VS Code refuses VP9."""

    def __init__(self, path, size, fps):
        # size = (width, height), both even (yuv420p halves the colour resolution); crf 20 = high quality
        self.frames = imageio_ffmpeg.write_frames(
            str(path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24", quality=None, macro_block_size=1,
            output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"])
        self.frames.send(None)  # starts ffmpeg

    def write(self, bgr):
        self.frames.send(np.ascontiguousarray(bgr).tobytes())

    def close(self):
        self.frames.close()


def put(image, text, x):
    cv2.putText(image, text, (x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="the <case>_training folder")
    parser.add_argument("--run", action="append", required=True,
                        help="clip:first:last frame, or just clip for the whole clip; repeatable")
    parser.add_argument("--every", type=int, default=1, help="draw every n-th frame (2 at 25 fps = real time)")
    parser.add_argument("--out", help="output folder (default: outputs/porcine/<case>/video_vs_ct/)")
    parser.add_argument("--stride", type=int, default=6, help="cast a ray every N pixels (overlay.png uses 4)")
    parser.add_argument("--scale", type=float, default=0.4, help="size of each panel relative to the video")
    parser.add_argument("--fps", type=float, default=25, help="playback speed; the video is 50 fps, so 25 = half speed")
    return parser.parse_args()


if __name__ == "__main__":
    main()
