"""Media decoding with ffmpeg: the audio track as mono 16 kHz float32, and one pass over the picture that finds the scene
cuts and keeps one frame per second of every sequence (SPEC §6.1)."""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
from PIL import Image

def audio_f32(path: str, sr: int, stream: int = 0) -> np.ndarray:
    """The whole audio track as mono float32 at `sr` Hz (decoded once; the sequences are sliced from memory)."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:a:{stream}", "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4")


def scaled_size(width: int, height: int, target_w: int) -> tuple[int, int]:
    """The size of that shape at width `target_w` (even height)."""
    return target_w, max(2, int(round(height * target_w / width / 2)) * 2)


def fitting_size(width: int, height: int, pixels: int) -> tuple[int, int]:
    """The size of that shape with about `pixels` pixels, never above the source: what a consumer that resizes every
    picture to `pixels` can use, and no more (even dimensions)."""
    k = min(1.0, (pixels / (width * height)) ** 0.5)
    return max(2, int(round(width * k / 2)) * 2), max(2, int(round(height * k / 2)) * 2)


@dataclass
class Frame:
    t: float                 # seconds from the start of the file: the frame's own timestamp (the writer turns it into a frame index)
    image: Image.Image
    cut: bool = False        # the first frame after a scene cut

    t_ms = property(lambda self: int(round(self.t * 1000)))


def sequence_frames(path: str, size: tuple[int, int], threshold: float, every_s: float) -> list[Frame]:
    """One decoding pass over the picture: the first frame of the file, the frame right after each scene cut (ffmpeg
    `select`, `scene` above `threshold`) and, after each of those, one frame every `every_s` seconds until the next cut. So
    the frames of a sequence are counted from its own first frame, never from the clock of the file, and every sequence has
    at least one. Resized to `size` (w, h), PIL RGB, in time order; the pictures are views of one buffer, not copies.

    Times are the frames' timestamps (the `metadata` filter prints them with the scene score `select` leaves on each frame).
    `cut` marks the first frame of a sequence: every frame whose score is above the threshold, however soon after the cut
    before it. Measured on four titles (1 028 such frames): 22 come less than a second after another, 3 to 25 frames
    later, and two of them are consecutive frames; they are short shots, and a rule that kept cuts a second apart would
    have hidden them inside the sequence before.

    Why not the `fps` filter: measured on a clip whose frame N has luma 16 + N, `fps=1` returns for second `n` the source
    frame at n + 0.42 ... n + 0.48 s (the last frame whose rounded timestamp is `n`), under the label `n`; for a sequence a
    few seconds long that is a frame of the neighbouring one. `0.999 * every_s`: the timestamps of frames one second apart
    differ by 1 s give or take a rounding error, and by a whole frame less when they are not."""
    w, h = size
    expr = f"gt(scene,{threshold})+isnan(prev_selected_t)+gte(t-prev_selected_t,{0.999 * every_s})"
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False, mode="w+", encoding="utf-8") as log:
        cmd = ["ffmpeg", "-v", "info", "-nostats", "-i", path, "-vf", f"select='{expr}',metadata=mode=print,scale={w}:{h}",
               "-fps_mode", "vfr", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, check=True).stdout
        log.seek(0)
        recs: list[list[float]] = []                                       # [time, scene score] per kept frame, in output order
        for line in log:
            if (m := re.search(r"pts_time:\s*(-?[0-9.]+)", line)):
                recs.append([float(m.group(1)), 0.0])
            elif recs and (m := re.search(r"lavfi\.scene_score=([0-9.]+)", line)):
                recs[-1][1] = float(m.group(1))
    n = min(len(out) // (w * h * 3), len(recs))
    view, one = memoryview(out), w * h * 3
    return [Frame(recs[i][0], Image.frombuffer("RGB", (w, h), view[i * one:(i + 1) * one], "raw", "RGB", 0, 1), recs[i][1] > threshold) for i in range(n)]


def pick_uniform(items: list, k: int) -> list:
    """k uniformly spread elements (like `overflow_strategy: uniform`)."""
    if len(items) <= k:
        return list(items)
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in idx]
