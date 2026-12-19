"""Profile `ene-2` (SPEC §6.1): media -> the model's fp32 vectors (the "master") -> one 1.0 packet under a storage policy.

One version per build, `REFERENCE` + `TIMELINE`, frames at the source's frame rate; the axis is that rate. Segments are frames
of the version (§2.3): a span given in seconds is rounded outwards (`floor(t0 · fps)`, `ceil(t1 · fps)`), a scene cut at
time `t` is the frame `round(t · fps)`.

The timeline is cut where the picture cuts, never on a clock: a **sequence** runs from one scene cut to the next (the first
from frame 0, the last to the end), the sequences tile the version, and each gives one `video` row and one `audio` row on
the same frames, beside the `frame` row of the picture at its cut. No length here is this file's own: a sequence is as
short or as long as the picture makes it, and the two limits on a row of sound are the model's (`model.audio_min_samples`,
`model.audio_max_samples`): sound longer than one context holds is written as the fewest equal parts that fit, each a row, and a
sequence whose sound is shorter than the model takes has no `audio` row. A version without pictures counts its frames in
samples of its sound, at the source's sample rate. How a video is sampled (`model.video_fps`, `model.video_max_frames`), the
token budgets and how much one context holds (`model.context_tokens`) are read from the model and are defaults, not bounds:
`build_title` takes others. The title row shows a few sequences spread over the title, the picture each opens on and the
whole sound of as many of them as its context holds.

Every stage is timed through `Telemetry`: wall / CPU time, peak VRAM, RSS, items/s, real-time factor. Media decoding (the
audio track; the cuts and one frame per second of every sequence) runs in parallel (two ffmpeg processes).

    built = build_title(path, Embedder(), title="Big Buck Bunny", year=2008, ids={"imdb": "tt1254207"}, synopsis="...", tags=[...])
    write_ene(built, "title.ene")                    # one packet under policy `compact` (§4.4)
    save_master(built, "title.master.npz")           # the fp32 rows, segments, texts, fingerprints and telemetry (for benchmarks)
    built = load_master("title.master.npz")          # back, without the model
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from functools import partial

import numpy as np

from . import __version__, media, probe
from .api import SectionSpec, VersionSpec, create, policy_of
from .container import ZERO16
from .telemetry import Telemetry

PROFILE = "ene-2"
# The profile's own choices: defaults of `build_title`, each a parameter, each written into the file (`generator.cutting`,
# `prep`). Everything else the pipeline needs to know it reads from the model (`ene.embed`).
CUT_THRESHOLD = 0.3                # a cut: a frame whose ffmpeg scene score is above this. ffmpeg's documentation of `select` calls 0.3-0.5 a sane
                                   # range; the low end, so that fewer real cuts are missed
FRAME_WIDTH = None                 # the width pictures are decoded at; None: the size the token budgets carry (`model.px_per_token`), never above the source
TITLE_SEQUENCES = 6                # the title row shows this many sequences, spread over the title: the picture each opens on, and its sound, whole
BATCH = {"images": 16, "audio": 8, "video": 2, "text": 32}             # rows per call of the model: they bound memory and speed, not content (a batch shape moves a vector by less than the int8 storage error, §7)


@dataclass
class SectionData:
    """One section as the pipeline produces it: unit fp32 rows, their segments in frames of the version (None in the title
    part), texts, provenance, the space and the input fingerprint `prep` (§2.7)."""
    id: str
    role: str
    modality: str
    vectors: np.ndarray
    times: np.ndarray | None = None
    texts: list[str] | None = None
    lang: str = ""
    ref: str = ""
    prep: dict | None = None
    space: str = field(kw_only=True)                 # the space the rows come from (§2.7): named by the pipeline, never implied

    count = property(lambda self: int(self.vectors.shape[0]))
    timeline = property(lambda self: self.times is not None)

    def spec(self, version_id: bytes) -> SectionSpec:
        return SectionSpec(self.id, version_id, modality=self.modality, role=self.role, vectors=self.vectors, times=self.times, texts=self.texts,
                           lang=self.lang, space=self.space, prep=self.prep, ref=self.ref)


@dataclass
class Built:
    """What `build_title` returns and `save_master` keeps: the title's identity, its one version, the description (§3.7), the
    sections, the timed stages."""
    title_id: bytes
    axis_fps: tuple[int, int]
    version: dict                                    # id, source_hash (16 bytes each), fps, duration (frames)
    description: dict
    sections: list[SectionData] = field(default_factory=list)
    timings: dict = field(default_factory=dict)      # {stage: wall seconds}
    telemetry: dict = field(default_factory=dict)    # Telemetry.to_dict() (+ "write")

    name = property(lambda self: (self.description.get("title") or {}).get("name"))
    duration_s = property(lambda self: self.version["duration"] * self.axis_fps[1] / self.axis_fps[0])
    n_vectors = property(lambda self: int(sum(s.count for s in self.sections)))

    def get(self, sid: str) -> SectionData:
        return next(s for s in self.sections if s.id == sid)

    def seconds(self, frames) -> np.ndarray:
        """Frames of the version (the reference: axis frames) as seconds."""
        return np.asarray(frames, dtype=np.float64) * (self.axis_fps[1] / self.axis_fps[0])

    def version_spec(self) -> VersionSpec:
        return VersionSpec(self.version["id"], source_hash=self.version["source_hash"], fps=self.version["fps"], duration=self.version["duration"], reference=True)

    @property
    def source(self) -> dict:
        return (self.description.get("versions") or {}).get(self.version["id"].hex(), {}).get("source", {})


# --- time -> frames (§2.3) ----------------------------------------------------------------------------------------------

def span_frames(t0: float, t1: float, fps: Fraction, duration: int | None = None) -> tuple[int, int]:
    """A span in seconds as frames `[f0, f1)`: floor / ceil, so it never shrinks; `f1` clipped to the version's length."""
    f0 = max(math.floor(t0 * fps), 0)
    f1 = math.ceil(t1 * fps)
    if duration is not None:
        f1 = min(f1, max(duration, f0 + 1))
    return f0, max(f1, f0 + 1)


def frame_at(t: float, fps: Fraction) -> int:
    return int(round(t * fps))


def sequences(cuts, duration: int) -> np.ndarray:
    """The sequences of a version as frames `[f0, f1)`, int32 `[n, 2]`: from one cut to the next, the first from frame 0, the
    last to `duration`. They tile the version: no gap, no overlap. `cuts`: the frame each cut lands on."""
    edges = sorted({0, int(duration)} | {int(c) for c in cuts if 0 < c < duration})
    return np.array(list(zip(edges[:-1], edges[1:])), np.int32).reshape(-1, 2)


def parts(segments, max_frames: int) -> np.ndarray:
    """Every segment longer than `max_frames` as the fewest equal parts that fit, the others as they are; int32 `[n, 2]`.
    For the one thing a model cannot take whole: more sound than its context holds."""
    out = []
    for a, b in np.asarray(segments).reshape(-1, 2).tolist():
        n = max(1, math.ceil((b - a) / max_frames))
        edges = [a + round(k * (b - a) / n) for k in range(n + 1)]
        out += [(x, y) for x, y in zip(edges[:-1], edges[1:]) if y > x]
    return np.array(out, np.int32).reshape(-1, 2)


def parse_srt(path: str) -> tuple[list[str], np.ndarray]:
    """SRT -> (texts, spans in seconds, float64[n, 2]). HTML tags removed; multi-line cues joined with a space."""
    txt = open(path, encoding="utf-8-sig", errors="replace").read()
    blocks = re.split(r"\n\s*\n", txt.strip())
    ts = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    texts, times = [], []
    for b in blocks:
        lines = b.strip().splitlines()
        hit = next(((i, ts.search(line)) for i, line in enumerate(lines) if ts.search(line)), None)
        if not hit:
            continue
        i, m = hit
        g = [int(x) for x in m.groups()]
        start = (g[0] * 60 + g[1]) * 60 + g[2] + g[3] / 1000
        end = (g[4] * 60 + g[5]) * 60 + g[6] + g[7] / 1000
        body = re.sub(r"<[^>]+>", "", " ".join(lines[i + 1:])).strip()
        if body:
            texts.append(body)
            times.append((start, end))
    return texts, np.array(times, dtype=np.float64).reshape(-1, 2)


def _centroid(x: np.ndarray) -> np.ndarray:
    c = x.mean(axis=0, keepdims=True)
    n = np.linalg.norm(c)
    return c / n if n else c


def _unit(x: np.ndarray) -> np.ndarray:
    """The model normalizes in bf16 (norms in [0.998, 1.004], §7); the writer renormalizes in fp32 before quantization."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


# --- the pipeline --------------------------------------------------------------------------------------------------------

def build_title(path: str, model, title: str, year: int | None = None, ids: dict | None = None, synopsis: str = "", synopsis_lang: str = "eng",
                tags: list[str] | None = None, people: list[str] | None = None, srt: dict[str, str] | None = None, kind: str = "movie",
                full_hash: bool = True, log=print, tel: Telemetry | None = None, contributor: str | None = None,
                cut_threshold: float = CUT_THRESHOLD, frame_width: int | None = FRAME_WIDTH, tokens: dict | None = None,
                video_fps: float | None = None, video_frames: int | None = None, title_sequences: int = TITLE_SEQUENCES) -> Built:
    """Profile `ene-2` on one source file. `model`: an `ene.embed.Embedder` or anything with its interface; every section is
    written into `model.space_id`. `srt`: {lang: path}; `people`: one string per cast member or character
    ("Michael Knight, played by David Hasselhoff").

    What the model is handed can be changed, and is written into the file: `tokens` ({"frame", "sequence", "title"}: the soft
    tokens of a picture in each kind of row; default: the model's own budgets), `video_fps` and `video_frames` (how a sequence
    is sampled for its `video` row; default: the model's own sampling), `frame_width`, `cut_threshold`, `title_sequences`."""
    sr = model.sr
    TOKENS = {"frame": model.image_tokens, "title": model.image_tokens, "sequence": model.video_tokens} | dict(tokens or {})
    video_fps, video_frames = video_fps or model.video_fps, video_frames or model.video_max_frames
    if video_frames * TOKENS["sequence"] > model.context_tokens:
        raise ValueError(f"{video_frames} frames of {TOKENS['sequence']} tokens do not fit the model's context of {model.context_tokens} tokens")
    tel = tel or Telemetry(title)
    ids, tags, people, srt = dict(ids or {}), list(tags or []), list(people or []), dict(srt or {})
    with tel.stage("probe") as rec:
        src = probe.source_dict(path, full_hash=full_hash)
        rec["source_mib"] = round(src["size_bytes"] / 2**20, 1)
    dur_s = src["duration_ms"] / 1000
    vid = src.get("video") or {}
    W, H = int(vid.get("width") or 0), int(vid.get("height") or 0)
    if W and vid.get("fps") and Fraction(vid["fps"]) > 0:
        fps = Fraction(vid["fps"])
    else:                                               # no pictures: a frame is a sample of the sound (§2.3), halved only while an i32 cannot count them
        fps = Fraction(next((a["sample_rate"] for a in src["audio"] if a.get("sample_rate")), sr))
        while dur_s * fps >= 2**31 - 1:
            fps /= 2
    axis_fps = (fps.numerator, fps.denominator)
    duration = int(vid["frames"]) if W and vid.get("frames") else math.ceil(dur_s * fps)
    log(f"[probe] {src['filename']}: {dur_s / 60:.1f} min, {W}x{H} @ {fps} ({duration} frames), {len(src['audio'])} audio, {len(src['subtitles'])} sub ({tel.stages[-1]['wall_s']:.1f}s)")

    # identities (§2.1, §2.2)
    sha = src["hash"].get("sha256")
    seed = bytes.fromhex(sha) if sha else hashlib.sha256(("fast:" + src["hash"]["fast"]).encode("utf-8")).digest()
    title_id = hashlib.sha256(("imdb:" + ids["imdb"]).encode("utf-8")).digest()[:16] if ids.get("imdb") else seed[:16]
    generator = f"ene {__version__} {PROFILE}"
    version_id = hashlib.sha256(seed + generator.encode("utf-8")).digest()[:16]
    source_hash = seed[:16] if sha else ZERO16

    # the input fingerprints of this profile (§2.7, §6.1): what moves a vector by more than the storage error
    # a picture is decoded at the size its largest token budget carries (the model resizes every picture to budget x
    # `px_per_token` pixels: fewer pixels than that and it enlarges them, more and they are thrown away), unless a width is given
    fw, fh = (0, 0) if not W else media.scaled_size(W, H, frame_width) if frame_width else media.fitting_size(W, H, max(TOKENS.values()) * model.px_per_token)
    p_text = {"profile": PROFILE, "prompt": "title: {title} | text: "}
    p_image = {"profile": PROFILE, "tokens": TOKENS["frame"], "resize": ["ffmpeg", "bicubic", fw, fh], "source": [W, H, vid.get("codec")], "lossy": None}
    p_video = dict(p_image, tokens=TOKENS["sequence"], frames=video_frames, fps=video_fps)
    p_audio = {"profile": PROFILE, "sample_rate": sr}    # the whole sound of the segment: nothing is cut, so no length moves the vector

    cutting = {"unit": "sequence", "detector": "ffmpeg select scene", "threshold": cut_threshold}

    description = {
        "title": {"name": title, "year": year, "kind": kind, "ids": ids,
                  "languages": {"audio": [a["lang"] for a in src["audio"]], "subs": sorted(set(list(srt) + [s["lang"] for s in src["subtitles"]]))}},
        "versions": {version_id.hex(): {
            "source": src,
            "generator": {"tool": "ene", "version": __version__, "profile": PROFILE, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cutting": cutting,
                          **({"contributor": contributor} if contributor else {}), "compute": model.compute() | {"batch_size": BATCH}},
            "alignment": {"method": "reference"}}},
        "spaces": {model.space_id: model.space()},
        "sections": {},
    }
    built = Built(title_id, axis_fps, {"id": version_id, "source_hash": source_hash, "fps": axis_fps, "duration": duration}, description)
    tel.meta |= {"title": title, "file": src["filename"], "duration_s": round(dur_s, 1), "video": f"{W}x{H}@{fps}" if W else None,
                 "video_codec": vid.get("codec"), "audio_streams": len(src["audio"]), "source_mib": round(src["size_bytes"] / 2**20, 1)}
    sec_desc = description["sections"]
    Sec = partial(SectionData, space=model.space_id)

    def add(s: SectionData, **more) -> SectionData:
        s.vectors = _unit(s.vectors)
        built.sections.append(s)
        if more:
            sec_desc[f"{version_id.hex()}/{s.id}"] = more
        return s

    # --- media (two ffmpeg processes in parallel) -----------------------------------------------------------------------
    def dec_audio():
        with tel.stage("decode_audio", media_s=round(dur_s, 1)) as rec:
            a = media.audio_f32(path, sr) if src["audio"] else np.zeros(0, np.float32)
            rec["samples"] = int(len(a)); rec["mib"] = round(a.nbytes / 2**20, 1)
            return a

    def dec_frames():
        with tel.stage("decode_frames", media_s=round(dur_s, 1), threshold=cut_threshold) as rec:
            f = media.sequence_frames(path, (fw, fh), threshold=cut_threshold, every_s=1 / video_fps) if W else []
            rec["items"] = len(f); rec["scene_cuts"] = sum(x.cut for x in f); rec["frame_px"] = list(f[0].image.size) if f else None
            rec["mib"] = round(sum(im.image.size[0] * im.image.size[1] * 3 for im in f) / 2**20, 1)
            return f

    with tel.stage("decode_media", media_s=round(dur_s, 1)) as rec:
        with ThreadPoolExecutor(2, thread_name_prefix="ffmpeg") as ex:
            fa, ff = ex.submit(dec_audio), ex.submit(dec_frames)
            audio, frames = fa.result(), ff.result()
        at = np.array([min(frame_at(f.t, fps), max(duration - 1, 0)) for f in frames], np.int64)      # the version frame each decoded frame is
        cuts = [f for f in frames if f.cut]
        seq = sequences([frame_at(f.t, fps) for f in cuts], duration)
        heard = parts(seq, math.floor(model.audio_max_samples / sr * fps))                 # the segments of the `audio` rows: the sequences, unless one has more sound than a context holds
        rec["audio_s"] = round(len(audio) / sr, 1); rec["frames"] = len(frames); rec["scene_cuts"] = len(cuts); rec["sequences"] = len(seq)
    seq_s = (seq[:, 1] - seq[:, 0]) / float(fps)
    if len(seq):
        tel.meta["sequences"] = {"count": len(seq), "cuts": len(cuts), "min_s": round(float(seq_s.min()), 2), "median_s": round(float(np.median(seq_s)), 2),
                                 "p90_s": round(float(np.percentile(seq_s, 90)), 2), "max_s": round(float(seq_s.max()), 2), "split": int(len(heard) - len(seq))}
    log(f"[media] audio {len(audio) / sr:.0f}s, {len(frames)} frames, {len(cuts)} scene cuts, {len(seq)} sequences"
        + (f" ({seq_s.min():.1f} / {np.median(seq_s):.1f} / {seq_s.max():.1f} s min / median / max)" if len(seq) else "") + f" ({tel.stages[-1]['wall_s']:.1f}s, in parallel)")

    def spans(windows_s) -> np.ndarray:
        return np.array([span_frames(a, b, fps, duration) for a, b in windows_s], np.int32).reshape(-1, 2)

    def samples(f: int) -> int:
        return min(int(round(f / fps * sr)), len(audio))

    # --- timeline part ---------------------------------------------------------------------------------------------------
    scenes = cuts or frames[:1]                                                # no cut found: the picture the title opens on
    if scenes:
        with tel.stage("frame", items=len(scenes), batch=BATCH["images"], tokens_per_item=TOKENS["frame"]) as rec:
            v = model.images([f.image for f in scenes], max_soft_tokens=TOKENS["frame"], batch_size=BATCH["images"])
        n = np.array([min(frame_at(f.t, fps), max(duration - 1, 0)) for f in scenes], np.int32)
        keep = np.r_[True, n[1:] > n[:-1]]                                  # one row per frame
        add(Sec("frame", "frame", "image", v[keep], np.stack([n[keep], n[keep] + 1], 1), prep=p_image))
        log(f"[frame] {int(keep.sum())} frames ({rec['wall_s']:.1f}s, {rec['ms_per_item']:.0f} ms/frame)")
    if len(audio):
        clips = [audio[samples(a):samples(b)] for a, b in heard]
        keep = [i for i, c in enumerate(clips) if len(c) >= model.audio_min_samples]    # the track can end before the picture
        if keep:
            clips = [clips[i] for i in keep]
            media_s = round(sum(len(c) for c in clips) / sr, 1)
            with tel.stage("audio", items=len(clips), media_s=media_s, batch=BATCH["audio"], tokens=int(media_s * 25)) as rec:
                v = model.audio(clips, batch_size=BATCH["audio"])
            add(Sec("audio", "sequence", "audio", v, heard[keep], prep=p_audio))
            log(f"[audio] {len(clips)} rows ({rec['wall_s']:.1f}s, {rec['realtime_factor']}x real time)")
    for lang, srt_path in srt.items():
        texts, times = parse_srt(srt_path)
        if not texts:
            continue
        with tel.stage(f"cue.{lang}", items=len(texts), batch=BATCH["text"]) as rec:
            v = model.documents(texts, title)
        add(Sec(f"cue.{lang}", "cue", "text", v, spans(times.tolist()), texts, lang=lang, prep=p_text), origin="external")
        log(f"[cue.{lang}] {len(texts)} cues ({rec['wall_s']:.1f}s)")
    if frames:
        clips = [media.pick_uniform([frames[i].image for i in range(*np.searchsorted(at, (a, b)))], video_frames) for a, b in seq]
        keep = [i for i, c in enumerate(clips) if c]
        if keep:
            clips = [clips[i] for i in keep]
            media_s, n_frames = round(float(seq_s[keep].sum()), 1), sum(len(c) for c in clips)
            with tel.stage("video", items=len(clips), media_s=media_s, frames=n_frames, batch=BATCH["video"], tokens=n_frames * TOKENS["sequence"]) as rec:
                v = model.video(clips, max_soft_tokens=TOKENS["sequence"], max_frames=video_frames, batch_size=BATCH["video"])
            add(Sec("video", "sequence", "video", v, seq[keep], prep=p_video))
            log(f"[video] {len(clips)} sequences, {n_frames} frames ({rec['wall_s']:.1f}s, {rec['realtime_factor']}x real time)")

    # --- title part ------------------------------------------------------------------------------------------------------
    with tel.stage("title", items=1 + bool(synopsis) + len(tags) + len(people)) as rec:
        shown = media.pick_uniform(list(range(len(seq))), title_sequences)      # sequences spread over the title
        first = np.searchsorted(at, seq[shown, 0]) if len(frames) and shown else []
        kf = [frames[i].image for i in first if i < len(frames)]                # the picture each of them opens on
        desc = f"title: {title} | text: {synopsis}".strip()
        if tags:
            desc += " Tags: " + ", ".join(tags) + "."

        def context(sounds: list) -> str:
            return (desc + " " + " ".join(["<|image|>"] * len(kf)) + " " + " ".join(["<|audio|>"] * len(sounds))).strip()

        sound = {i: audio[samples(seq[i, 0]):samples(seq[i, 1])] for i in shown} if len(audio) else {}
        heard_whole = []                                                         # their sound, each whole or not at all: as many as the context holds, the shorter first
        for i in sorted((i for i in sound if len(sound[i]) >= model.audio_min_samples), key=lambda i: len(sound[i])):
            seg = [sound[j] for j in sorted(heard_whole + [i])]
            if model.tokens(context(seg), images=kf or None, audio=seg, image_tokens=TOKENS["title"]) > model.context_tokens:
                break
            heard_whole.append(i)
        seg = [sound[i] for i in sorted(heard_whole)]                            # in the order of the title
        v0 = model.interleaved(context(seg), images=kf or None, audio=seg or None, image_tokens=TOKENS["title"])
        p_title = dict(p_text)
        if kf:
            p_title |= {k: v for k, v in p_image.items() if k != "profile"} | {"images": len(kf), "tokens": TOKENS["title"]}
        if seg:
            p_title |= {"sample_rate": sr, "audio_segments": len(seg)}     # whole sequences: nothing is cut to a length
        add(Sec("title", "title", "mixed", v0, texts=[title], prep=p_title))
        if synopsis:
            add(Sec("synopsis", "synopsis", "text", model.documents([synopsis], title), texts=[synopsis], lang=synopsis_lang, prep=p_text))
        if tags:
            add(Sec("tag", "tag", "text", model.documents(tags, title), texts=list(tags), prep=p_text))
        if people:
            add(Sec("person", "person", "text", model.documents(people, title), texts=list(people), prep=p_text))
        for s in [s for s in built.sections if s.timeline]:                      # k = 1 summaries (§2.6, §8.3)
            add(Sec(f"summary.{s.id}", "summary", s.modality, _centroid(s.vectors), lang=s.lang, ref=s.id, prep=dict(s.prep or {}, summary="centroid")))
        rec["images"] = len(kf); rec["audio_segments"] = len(seg); rec["tags"] = len(tags); rec["people"] = len(people)
    log(f"[title] title row ({len(kf)} frames, {len(seg)} audio segments), {len(tags)} tags, {len(people)} people, summaries ({rec['wall_s']:.1f}s)")

    tel.meta["n_vectors"] = built.n_vectors
    tel.meta["model_load_s"] = round(getattr(model, "load_s", 0.0), 2)
    built.telemetry = tel.to_dict()
    built.timings = tel.timings()
    return built


# --- writing and the master ---------------------------------------------------------------------------------------------

def write_ene(built: Built, out_path: str, policy=None) -> int:
    """One packet for the title under the storage policy (§4.4): its version record, every section, the description."""
    pol = policy_of(policy)
    t0 = time.perf_counter()
    vid = built.version["id"]
    n = create(out_path, built.title_id, built.axis_fps, versions=[built.version_spec()], sections=[s.spec(vid) for s in built.sections],
               description=built.description, policy=pol)
    built.telemetry.setdefault("write", {})[out_path] = {"bytes": n, "wall_s": round(time.perf_counter() - t0, 3), "policy": pol.name}
    return n


MASTER_FORMAT = "ene-master-1"


def save_master(built: Built, path: str) -> None:
    """The fp32 rows, segments, texts, provenance, description and telemetry (npz), for benchmarks without re-embedding."""
    arrays, metas = {}, []
    for s in built.sections:
        arrays[f"v:{s.id}"] = s.vectors
        if s.times is not None:
            arrays[f"t:{s.id}"] = s.times
        if s.texts is not None:
            arrays[f"x:{s.id}"] = np.array(s.texts, dtype=object)
        metas.append({"id": s.id, "role": s.role, "modality": s.modality, "lang": s.lang, "ref": s.ref, "prep": s.prep, "space": s.space})
    meta = {"format": MASTER_FORMAT, "title_id": built.title_id.hex(), "axis_fps": list(built.axis_fps),
            "version": {"id": built.version["id"].hex(), "source_hash": built.version["source_hash"].hex(), "fps": list(built.version["fps"]), "duration": built.version["duration"]},
            "description": built.description, "sections": metas, "timings": built.timings, "telemetry": built.telemetry}
    arrays["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(path, **arrays, allow_pickle=True)


def load_master(path: str) -> Built:
    z = np.load(path, allow_pickle=True)
    m = json.loads(str(z["meta"]))
    if m.get("format") != MASTER_FORMAT:
        raise ValueError(f"{path}: not an {MASTER_FORMAT} master")
    v = m["version"]
    b = Built(bytes.fromhex(m["title_id"]), tuple(m["axis_fps"]), {"id": bytes.fromhex(v["id"]), "source_hash": bytes.fromhex(v["source_hash"]), "fps": tuple(v["fps"]), "duration": int(v["duration"])},
              m["description"], timings=m.get("timings", {}), telemetry=m.get("telemetry", {}))
    for meta in m["sections"]:
        sid = meta["id"]
        b.sections.append(SectionData(sid, meta["role"], meta["modality"], z[f"v:{sid}"], z[f"t:{sid}"] if f"t:{sid}" in z else None,
                                      list(z[f"x:{sid}"]) if f"x:{sid}" in z else None, meta.get("lang", ""), meta.get("ref", ""), meta.get("prep"), space=meta["space"]))
    return b
