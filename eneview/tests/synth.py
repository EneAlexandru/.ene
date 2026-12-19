"""Synthetic `.ene` files for the viewer's tests: one title in two versions (25 fps reference, a 30 fps re-render of the
same content mapped onto the axis with `a = 25/30`), random unit vectors, no model."""

from __future__ import annotations

import hashlib

import numpy as np

import ene
from ene.api import SectionSpec, VersionSpec

SPACE = "eg2-768"
TITLE = hashlib.sha256(b"imdb:tt0000042").digest()[:16]
V25 = hashlib.sha256(b"version at 25 fps").digest()[:16]
V30 = hashlib.sha256(b"version at 30 fps").digest()[:16]
DUR_S = 120
P_VIDEO = {"profile": "test", "tokens": 70, "frames": 30, "fps": 1}
P_TEXT = {"profile": "test", "prompt": "title: {title} | text: "}


def unit(rng, n, d=768):
    x = rng.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


CUTS_S = [0, 12, 30, 45, 71, 76, 93, DUR_S]


def sequences(fps: int) -> np.ndarray:
    """Seven sequences of unequal length that tile `DUR_S` seconds, cut at `CUTS_S`, in frames at `fps`."""
    return np.array([[a * fps, b * fps] for a, b in zip(CUTS_S[:-1], CUTS_S[1:])], np.int32)


def description(name: str, vid: bytes, filename: str, fps: int, size: int | None = None) -> dict:
    src = {"filename": filename, "video": {"codec": "h264", "width": 320, "height": 180, "fps": f"{fps}/1"}, "audio": [{"codec": "aac", "channels": 1}]}
    if size is not None:
        src["size_bytes"] = size
    return {"title": {"name": name, "year": 2026, "kind": "movie", "ids": {"imdb": "tt0000042"}},
            "versions": {vid.hex(): {"source": src, "generator": {"tool": "test", "created": "2026-01-01T00:00:00+00:00"}}},
            "spaces": {SPACE: {"dim": 768, "mrl": [768, 512, 256, 128]}}}


def make_reference(path: str, seed: int = 7, name: str = "Synthetic", filename: str = "clip.mp4", size: int | None = None) -> dict:
    """The 25 fps reference version: title, tags, 7 video sequences, 10 single frames, 5 cues. Returns its fp32 rows by id."""
    rng = np.random.default_rng(seed)
    x = {"title": unit(rng, 1), "tag": unit(rng, 3), "video": unit(rng, 7), "frame": unit(rng, 10), "cue.ron": unit(rng, 5)}
    frames = np.array([[i * 250 + 10, i * 250 + 11] for i in range(10)], np.int32)
    cues = np.array([[i * 20 * 25, i * 20 * 25 + 75] for i in range(5)], np.int32)
    ene.create(path, TITLE, (25, 1), versions=[VersionSpec(V25, fps=(25, 1), duration=DUR_S * 25, reference=True, source_hash=b"\x11" * 16)],
               description=description(name, V25, filename, 25, size), sections=[
        SectionSpec("title", V25, space=SPACE, modality="mixed", role="title", vectors=x["title"], texts=[name], prep=P_TEXT),
        SectionSpec("tag", V25, space=SPACE, modality="text", role="tag", vectors=x["tag"], texts=["a", "b", "c"], prep=P_TEXT),
        SectionSpec("video", V25, space=SPACE, modality="video", role="sequence", vectors=x["video"], times=sequences(25), prep=P_VIDEO),
        SectionSpec("frame", V25, space=SPACE, modality="image", role="frame", vectors=x["frame"], times=frames, prep={"profile": "test", "tokens": 280}),
        SectionSpec("cue.ron", V25, space=SPACE, modality="text", role="cue", lang="ron", vectors=x["cue.ron"], times=cues,
                    texts=[f"line {i}" for i in range(5)], prep=P_TEXT)])
    return x


def make_rerender(path: str, x: dict, seed: int = 8, noise: float = 0.01, name: str = "Synthetic", filename: str = "clip30.mp4") -> dict:
    """The same title as a 30 fps version (`a = 25/30`, so its frames land on the same axis spans): the same video sequences
    with a little noise (another rendering of the same content), under another fingerprint. Returns its rows."""
    rng = np.random.default_rng(seed)
    v = x["video"] + noise * rng.standard_normal(x["video"].shape).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ene.create(path, TITLE, (25, 1), versions=[VersionSpec(V30, fps=(30, 1), duration=DUR_S * 30, map_a=25 / 30, map_b=0.0)],
               description=description(name, V30, filename, 30), sections=[
        SectionSpec("video", V30, space=SPACE, modality="video", role="sequence", vectors=v, times=sequences(30), prep=dict(P_VIDEO, tokens=140))])
    return {"video": v}
