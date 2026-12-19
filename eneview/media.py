"""Pictures, sound and playback from the source file of a version, through ffmpeg.

What the documentation says, and what was verified here:

- **Seeking** (ffmpeg.html, `-ss`): as an input option "it is not possible to seek exactly, so ffmpeg will seek to the closest
  seek point before position. When transcoding and -accurate_seek is enabled (the default), this extra segment between the
  seek point and position will be decoded and discarded. When doing stream copy [...] it will be preserved." As an output
  option it "decodes but discards input until the timestamps reach position". `-t` after the input bounds the output
  duration ("stop writing the output after its duration reaches duration"); `-to` is never combined with it.
- **The input seek alone is not frame-exact next to a keyframe** (measured on Big Buck Bunny, H.264 with B-frames and a
  keyframe on the first frame of a shot): asked for either of the last two frames before that keyframe, `-ss` before `-i`
  returns the keyframe, the first picture of the next shot. Those frames come after the keyframe in decoding order, the seek
  lands on it and they are lost. Scene cuts are where encoders put keyframes and where sequences end, so every picture
  command seeks in two steps: an input `-ss` one second early (`LEAD_S`, far more than any reordering delay), then an output
  `-ss` for the rest, which discards decoded frames by their timestamps. After an input `-ss s` the timestamps are counted
  from `s`, so the output seek is `t - s`.
- **One frame** (measured on a clip whose frame N is a flat grey of luma 30 + 2 N, with B-frames, and on the cuts of Big
  Buck Bunny): the first frame out is the first whose timestamp is >= the position. Frame `f` of a version at `num/den` fps
  has the timestamp `f * den / num`, so any position in `((f-1) * den/num, f * den/num]` returns it; the grabber asks for
  the middle of that interval, `(f - 0.5) * den/num`, half a frame away from either rounding error. Asking for the middle
  of the frame's own interval returns frame `f + 1`, and nothing at all for the last frame. A clip of the frames `[f0, f1)`
  starts the same half frame early and lasts half a frame longer than `(f1 - f0) * den/num`: measured with libx264 and
  NVENC, `-t` keeps N frames for any duration in `(N, N + 1]` frame lengths counted from that start, so the half frame sits
  in the middle of the window. That held on MP4 sources and gave one frame too many on Matroska ones (25 fps, AV1) once the
  seek became two steps, so the picture of a clip is also bounded by its count, `-frames:v N`; `-t` still bounds the sound.
- **Fragmented MP4** (ffmpeg-formats.html, mov/mp4 muxer): `frag_keyframe` "start a new fragment at each video keyframe";
  `empty_moov` makes the initial moov empty (`ffmpeg -h muxer=mp4`), so nothing has to be rewritten at the end and the
  output can go to a pipe; `default_base_moof` avoids absolute offsets in the fragments; `faststart` "will not work in
  various situations such as fragmented output" and is not used on a pipe. The docs do not address pipes explicitly; the
  combination was verified by playing the stream in Chrome.
- **Browsers** (MDN media guides): MP4 and WebM play in every browser; H.264 + AAC in MP4 is the combination every major
  browser supports; AV1 plays in MP4 and WebM in Chrome, Edge and Firefox. Matroska (`.mkv`) in `<video>` and AC-3 audio are
  not documented as supported anywhere, so a source is handed to the browser as it is (`direct`) only when its container
  is MP4 / WebM and its codecs are on the documented lists; anything else is transcoded on demand (`stream`): H.264 at most
  720 lines high + stereo AAC, the practice of every media server.
- **A stream has no Range support**: the page seeks by asking for a new stream starting where it wants to be; the player in
  `web/player.js` hides the difference.
- **Sound alone** is encoded whole into the cache (a few hundred KB) and served as a file with Range support, so the browser
  knows its length and can scrub it. `showwavespic` draws its waveform ("Convert input audio to a video output single
  picture"; options `size`, `colors`, `scale`).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

DIRECT_EXT = {".mp4", ".m4v", ".mov", ".webm"}
DIRECT_VIDEO = {"h264", "vp8", "vp9", "av1"}
DIRECT_AUDIO = {"aac", "mp3", "opus", "vorbis", "flac"}
STREAM_HEIGHT = 720
LEAD_S = 1.0                     # how early the input seek lands before the position the output seek then finds exactly (module docstring)
MAX_STREAMS = 6                  # concurrent transcodes (four compared titles playing, plus slack)
CACHE_BYTES = 512 << 20          # the disk cache is trimmed to this at start and every few hundred writes
MIME = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class MediaError(RuntimeError):
    pass


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def playability(source: dict, path: str) -> str:
    """`direct` when the browser can be handed the file itself, `stream` when it has to be transcoded (module docstring)."""
    if os.path.splitext(path)[1].lower() not in DIRECT_EXT:
        return "stream"
    video = (source.get("video") or {}).get("codec")
    audio = [a.get("codec") for a in source.get("audio") or []]
    if video is not None and video not in DIRECT_VIDEO:
        return "stream"
    if audio and audio[0] not in DIRECT_AUDIO:
        return "stream"
    return "direct" if video is not None or audio else "stream"


def frame_time(f: float, fps: tuple[int, int]) -> float:
    """The seek position that makes ffmpeg return frame `f` first: half a frame before its timestamp (module docstring)."""
    return max(0.0, (f - 0.5) * fps[1] / fps[0])


class Cache:
    """Small files on disk keyed by what produced them: the source file (path, size, mtime) and the request."""

    def __init__(self, root: str | os.PathLike, cap: int = CACHE_BYTES):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cap, self._writes, self._lock = cap, 0, threading.Lock()
        self.trim()

    def path(self, source: str, *what, ext: str) -> Path:
        st = os.stat(source)
        h = hashlib.sha1(repr((os.path.abspath(source), st.st_size, int(st.st_mtime), what)).encode("utf-8")).hexdigest()
        d = self.root / h[:2]
        d.mkdir(exist_ok=True)
        return d / (h[2:] + ext)

    def put(self, p: Path, data: bytes) -> None:
        tmp = p.with_suffix(p.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        with self._lock:
            self._writes += 1
            due = self._writes % 400 == 0
        if due:
            self.trim()

    def trim(self) -> None:
        files = []
        for p in self.root.glob("??/*"):
            try:
                st = p.stat()
            except OSError:
                continue
            files.append((st.st_atime, st.st_size, p))
        total = sum(f[1] for f in files)
        for _, size, p in sorted(files):
            if total <= self.cap:
                break
            try:
                p.unlink()
                total -= size
            except OSError:
                pass


class Media:
    """The ffmpeg jobs of the viewer. Short jobs (a frame, a waveform, a sound clip) run a few at a time and are cached on
    disk; streams are limited in number and stop when their reader goes away."""

    def __init__(self, cache_dir: str | os.PathLike, jobs: int = 4):
        self.cache = Cache(cache_dir)
        self._jobs = threading.BoundedSemaphore(jobs)
        self._streams = threading.BoundedSemaphore(MAX_STREAMS)
        self._encoder: list[str] | None = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- short jobs
    def _run(self, cmd: list[str]) -> bytes:
        with self._jobs:
            r = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
        if not r.stdout:
            raise MediaError((r.stderr.decode("utf-8", "replace").strip().splitlines() or ["ffmpeg produced nothing"])[-1])
        return r.stdout

    def _cached(self, p: Path, cmd: list[str]) -> bytes:
        try:
            return p.read_bytes()
        except OSError:
            pass
        data = self._run(cmd)
        self.cache.put(p, data)
        return data

    def frame(self, path: str, t: float, width: int = 320) -> bytes:
        """The picture shown at second `t`, as JPEG `width` pixels wide, in the display aspect ratio (a 4:3 film stored
        as 1280x720 with non-square pixels comes out 4:3, as a player shows it)."""
        t = max(0.0, t)
        p = self.cache.path(path, "frame", round(t, 4), width, "dar", "lead", ext=".jpg")
        pre = max(0.0, t - LEAD_S)
        return self._cached(p, ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{pre:.4f}", "-i", path, "-ss", f"{t - pre:.4f}", "-map", "0:v:0", "-frames:v", "1",
                                "-vf", f"scale={width}:'trunc({width}/dar/2)*2',setsar=1", "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"])

    def wave(self, path: str, t0: float, t1: float, width: int = 600, height: int = 80, color: str = "0x3987e5") -> bytes:
        """The waveform of `[t0, t1)` of the first audio stream, mixed to mono, as a PNG with a transparent background."""
        p = self.cache.path(path, "wave", round(t0, 3), round(t1, 3), width, height, color, ext=".png")
        return self._cached(p, ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t0:.3f}", "-t", f"{max(t1 - t0, 0.05):.3f}", "-i", path,
                                "-filter_complex", f"[0:a:0]aformat=channel_layouts=mono,showwavespic=s={width}x{height}:colors={color}:scale=sqrt[w]",
                                "-map", "[w]", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"])

    def audio(self, path: str, t0: float, t1: float) -> Path:
        """`[t0, t1)` of the first audio stream as a complete AAC / MP4 file in the cache (served with Range support)."""
        p = self.cache.path(path, "audio", round(t0, 3), round(t1, 3), ext=".m4a")
        if not p.exists():
            self.cache.put(p, self._run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t0:.3f}", "-t", f"{max(t1 - t0, 0.05):.3f}", "-i", path,
                                         "-map", "0:a:0", "-vn", "-c:a", "aac", "-b:a", "160k", "-ac", "2",
                                         "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "1000000", "-f", "mp4", "pipe:1"]))
        return p

    # ---------------------------------------------------------------- streams
    def encoder(self) -> list[str]:
        """The H.264 encoder arguments: NVENC when a one-frame trial succeeds on this machine, else libx264 `veryfast`."""
        with self._lock:
            if self._encoder is None:
                self._encoder = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
                if os.environ.get("ENEVIEW_NO_NVENC") != "1":
                    try:
                        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc=size=256x144:rate=25:duration=0.2", "-c:v", "h264_nvenc",
                                            "-f", "null", "-"], capture_output=True, timeout=20, creationflags=_NO_WINDOW)
                        if r.returncode == 0:
                            self._encoder = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "24", "-b:v", "0"]
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            return self._encoder

    def stream_cmd(self, path: str, t0: float, t1: float | None, fps: float = 25.0, height: int = STREAM_HEIGHT) -> list[str]:
        t0 = max(t0, 0.0)
        pre = max(0.0, t0 - LEAD_S)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{pre:.4f}", "-i", path, "-ss", f"{t0 - pre:.4f}"]
        if t1 is not None:                            # the sound by duration, the picture by count: the frames [f0, f1) and no other
            cmd += ["-t", f"{max(t1 - t0, 0.04):.4f}", "-frames:v", str(max(1, round((t1 - t0) * fps - 0.5)))]
        gop = max(12, int(round(fps * 2)))            # a fragment per keyframe: two seconds at most before the first picture
        return cmd + ["-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn", *self.encoder(), "-pix_fmt", "yuv420p", "-vf", f"scale=-2:'min({height},ih)'",
                      "-g", str(gop), "-c:a", "aac", "-b:a", "160k", "-ac", "2",
                      "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"]

    def stream(self, path: str, t0: float, t1: float | None, fps: float = 25.0, height: int = STREAM_HEIGHT):
        """A generator of fragmented-MP4 bytes for `[t0, t1)` (to the end when `t1` is None). The ffmpeg process is killed
        when the generator is closed, which is what happens when the browser drops the connection."""
        if not self._streams.acquire(timeout=5):
            raise MediaError("too many streams are running")
        try:
            proc = subprocess.Popen(self.stream_cmd(path, t0, t1, fps, height), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
        except OSError:
            self._streams.release()
            raise

        def gen():
            try:
                while True:
                    chunk = proc.stdout.read(64 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                if proc.poll() is None:
                    proc.kill()
                try:
                    proc.stdout.close()
                    proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
                self._streams.release()

        return gen()


def sha256_prefix(path: str, n: int = 16, chunk: int = 1 << 22, progress=None) -> bytes:
    """The first `n` bytes of the file's sha256: what a version record keeps as `source_hash` (SPEC §2.2)."""
    h = hashlib.sha256()
    done, t = 0, time.time()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
            done += len(b)
            if progress and time.time() - t > 0.5:
                progress(done)
                t = time.time()
    return h.digest()[:n]
