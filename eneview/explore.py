"""What the viewer computes from open `.ene` titles: pure numpy over `ene.api`, no server, no media.

Units. A timeline row carries a segment `[f0, f1)` in the frames of its version (SPEC §2.3). The viewer shows it three ways:
version frames (as stored), axis frames (`f_axis = a*f + b`, rounded outwards, SPEC §2.8) and milliseconds. There are two
clocks in milliseconds and they differ as soon as a version is not the reference: the *version clock* (`f * den / num` of the
version's frame rate: where the row is in that version's source file, what the player and the frame grabber need) and the
*axis clock* (axis frames at the axis rate: where the row is in the title, what timelines of several versions share).
"""

from __future__ import annotations

import numpy as np

from ene import api
from ene import container as C
from ene.quant import mrl

MATRIX_MAX_SIDE = 1024          # a similarity matrix larger than this on a side is max-pooled down to it
MODALITY_ORDER = ("video", "audio", "image", "text", "mixed")     # the order modalities are listed and drawn in
NEIGHBOURS = 8                  # nearest rows kept per row and modality in a cloud, unless the caller asks for another number
CLOUD_BLOCK = 2048              # rows scored at once while the neighbours are found: bounds memory (block x rows floats), not content


def ms(frames, fps: tuple[int, int]) -> np.ndarray:
    """Frames at `fps = (num, den)` -> milliseconds (float64)."""
    return np.asarray(frames, dtype=np.float64) * (1000.0 * fps[1] / fps[0])


def key_of(s: api.Section) -> str:
    return f"{s.version_id.hex()}/{s.id}"


def section_bytes(s: api.Section) -> int:
    """Bytes a section occupies in the file; a shared `vectors` / `scale` block (SPEC §3.6) is attributed by row share."""
    r, rec, total = s.raw, s.raw.rec, 0
    for name, _f_off, f_len, f_raw in C._BLOCK_FIELDS:
        if name != "vectors" and not r.encoded(name):
            continue
        enc, raw = int(rec[f_len]), int(rec[f_raw])
        if r.row_offset is not None and name in ("vectors", "scale") and raw:
            enc = int(round(enc * r.count * (r.row_bytes if name == "vectors" else 4) / raw))
        total += enc
    return total


def section_static(s: api.Section) -> dict:
    """The record of a section, without its columns."""
    r = s.raw
    return {"key": key_of(s), "id": r.id, "version": r.version_id.hex(), "part": s.part, "role": r.role, "modality": r.modality_name, "lang": r.lang,
            "count": r.count, "space": r.space, "dim": r.dim, "dim_real": r.dim_real, "quant": r.quant, "codec": r.codec, "rev": r.rev, "ref": r.ref,
            "prep": f"{r.prep:016x}" if r.prep else "", "prep_object": s.prep_object, "bytes": section_bytes(s),
            "has_text": bool(r.flags & C.S_HAS_TEXT), "has_time": r.timeline, "shared": r.row_offset is not None}


def ordered(t: api.Title) -> list[api.Section]:
    """Title part first, then the timeline; inside a part by id, then by version."""
    return sorted(t, key=lambda s: (s.raw.timeline, s.id, s.version_id))


def duration_axis_frames(t: api.Title) -> int:
    """The title's length on its axis: the furthest end of any timeline version, else of any timeline row."""
    end = 0
    for v in t.versions.values():
        if v.timeline and v.duration:
            end = max(end, int(v.to_axis(np.array([0, v.duration]))[1]))
    if end == 0:
        for s in t:
            ax = s.axis_times
            if ax is not None and len(ax):
                end = max(end, int(ax[:, 1].max()))
    return end


def version_static(t: api.Title, v: C.Version) -> dict:
    d = ((t.description.get("versions") or {}).get(v.id.hex()) or {})
    return {"id": v.id.hex(), "fps": list(v.fps), "map_a": v.map_a, "map_b": v.map_b, "duration": v.duration, "rev": v.rev, "reference": v.reference,
            "timeline": v.timeline, "source_hash": v.source_hash.hex() if any(v.source_hash) else "",
            "duration_ms": float(ms(v.duration, v.fps)) if v.timeline and v.fps[0] else 0.0,
            "source": d.get("source") or {}, "generator": d.get("generator") or {}, "alignment": d.get("alignment") or {}}


def title_static(t: api.Title) -> dict:
    """What identifies a title and its versions and sections, without any column."""
    desc = t.description
    info = desc.get("title") or {}
    secs = [section_static(s) for s in ordered(t)]
    return {"name": t.name, "year": info.get("year"), "kind": info.get("kind"), "ids": info.get("ids") or {}, "title_id": t.title_id.hex(),
            "axis_fps": list(t.axis_fps), "duration_ms": float(ms(duration_axis_frames(t), t.axis_fps)),
            "versions": [version_static(t, v) for v in t.versions.values()], "sections": secs,
            "n_rows": sum(s["count"] for s in secs), "spaces": desc.get("spaces") or {}}


# --------------------------------------------------------------------------------------- rows
def rows(s: api.Section, offset: int = 0, limit: int | None = None) -> dict:
    """Rows `[offset, offset + limit)` of a section as columns: version frames, axis frames, both clocks in ms, texts."""
    n = s.count
    a = max(0, min(int(offset), n))
    b = n if limit is None else max(a, min(a + int(limit), n))
    out: dict = {"key": key_of(s), "count": n, "offset": a, "n": b - a, "timeline": s.raw.timeline}
    tx = s.texts
    out["text"] = tx[a:b] if tx else None
    tm = s.times
    if tm is None:
        return out
    v, t = s.raw.version, s.title
    ax = s.axis_times
    out |= {"f0": tm[a:b, 0], "f1": tm[a:b, 1], "a0": ax[a:b, 0], "a1": ax[a:b, 1],
            "v0": np.rint(ms(tm[a:b, 0], v.fps)).astype(np.int64), "v1": np.rint(ms(tm[a:b, 1], v.fps)).astype(np.int64),
            "t0": np.rint(ms(ax[a:b, 0], t.axis_fps)).astype(np.int64), "t1": np.rint(ms(ax[a:b, 1], t.axis_fps)).astype(np.int64)}
    return out


def lanes(t: api.Title) -> list[dict]:
    """One lane per timeline section: the rows' spans on the axis clock, in ms (what a timeline draws), the first frame of
    each row in its own version (the picture a row is shown by), and whether every row is a single frame (`instant`: a lane
    of pictures at moments, such as the cuts, not of stretches of time)."""
    out = []
    for s in ordered(t):
        ax = s.axis_times
        if ax is None:
            continue
        r = s.raw
        out.append({"key": key_of(s), "id": r.id, "version": r.version_id.hex(), "role": r.role, "modality": r.modality_name, "lang": r.lang, "count": r.count,
                    "space": r.space, "t0": np.rint(ms(ax[:, 0], t.axis_fps)).astype(np.int64), "t1": np.rint(ms(ax[:, 1], t.axis_fps)).astype(np.int64),
                    "f0": s.times[:, 0], "instant": bool(np.all(s.times[:, 1] - s.times[:, 0] <= 1))})
    return out


def _span(s: api.Section, i: int) -> dict | None:
    tm = s.times
    if tm is None:
        return None
    v, t, ax = s.raw.version, s.title, s.axis_times
    f0, f1, a0, a1 = int(tm[i, 0]), int(tm[i, 1]), int(ax[i, 0]), int(ax[i, 1])
    return {"f0": f0, "f1": f1, "a0": a0, "a1": a1, "frames": f1 - f0,
            "v0": float(ms(f0, v.fps)), "v1": float(ms(f1, v.fps)), "t0": float(ms(a0, t.axis_fps)), "t1": float(ms(a1, t.axis_fps)),
            "fps": list(v.fps), "axis_fps": list(t.axis_fps), "map_a": v.map_a, "map_b": v.map_b}


def _widths(t: api.Title, s: api.Section) -> list[int]:
    ladder = ((t.description.get("spaces") or {}).get(s.raw.space) or {}).get("mrl") or []
    ws = sorted({int(w) for w in ladder if 0 < int(w) <= s.raw.dim} | {s.raw.dim}, reverse=True)
    return ws


def row_detail(t: api.Title, s: api.Section, i: int) -> dict:
    """Everything the inspector shows about one row: its span in every unit, its provenance, facts about its vector."""
    if not 0 <= i < s.count:
        raise IndexError(f"row {i} of {s.count}")
    x = s.vectors
    v = np.asarray(x[i], dtype=np.float32)
    norm = float(np.linalg.norm(v))
    tx = s.texts
    sc = s.scale

    def cos(j: int) -> float | None:
        if not 0 <= j < s.count:
            return None
        w = x[j]
        d = float(np.linalg.norm(w)) * norm
        return float(v @ w) / d if d else None

    return {"key": key_of(s), "i": int(i), "count": s.count, "section": section_static(s), "span": _span(s, i), "text": tx[i] if tx else None,
            "vector": {"dim": int(v.shape[0]), "norm": norm, "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std()),
                       "scale": None if sc is None else float(sc[i]), "values": v,
                       "prefix": [{"dim": w, "norm": float(np.linalg.norm(v[:w])) / norm if norm else 0.0} for w in _widths(t, s)],
                       "cos_prev": cos(i - 1), "cos_next": cos(i + 1)}}


def overlapping(t: api.Title, s: api.Section, i: int, per_section: int = 3) -> list[dict]:
    """The rows of the other timeline sections that share axis frames with row `i`: what else the file says about this
    moment. Per section the `per_section` rows with the largest overlap; the cosine is given inside one space only."""
    ax = s.axis_times
    if ax is None:
        return []
    a0, a1 = int(ax[i, 0]), int(ax[i, 1])
    q = np.asarray(s.vectors[i], dtype=np.float32)
    out = []
    for o in ordered(t):
        oa = o.axis_times
        if oa is None or o is s:
            continue
        ov = np.minimum(oa[:, 1], a1) - np.maximum(oa[:, 0], a0)
        idx = np.nonzero(ov > 0)[0]
        if not len(idx):
            continue
        idx = idx[np.argsort(-ov[idx], kind="stable")][:per_section]
        sc = o.scores(q)[0] if o.raw.space == s.raw.space else None
        tx = o.texts
        for j in sorted(idx.tolist()):
            out.append({"key": key_of(o), "id": o.id, "version": o.version_id.hex(), "role": o.role, "modality": o.modality_name, "i": j,
                        "span": _span(o, j), "overlap": int(ov[j]), "score": None if sc is None else float(sc[j]), "text": tx[j] if tx else None})
    return out


# --------------------------------------------------------------------------------------- scores
def _hit(s: api.Section, i: int, score: float, mean: float, std: float) -> dict:
    tx = s.texts
    return {"i": int(i), "score": float(score), "z": float((score - mean) / std) if std > 0 else 0.0, "span": _span(s, i), "text": tx[i] if tx else None}


def score_title(t: api.Title, q, space: str, dim: int | None = None, k: int = 8, full: bool = True, probe: tuple[str, int] | None = None) -> list[dict]:
    """One vector against every section of a title that lives in `space`: per section the score of every row (`full`), the
    top `k` rows and the section's own statistics. A cosine is comparable inside a section, hardly between titles (SPEC §7:
    ranks and relative scores, not thresholds), hence the z-score of every hit within its section. `probe = (key, row)` marks
    the row the vector was taken from, which scores 1 against itself."""
    out = []
    for s in ordered(t):
        r = s.raw
        if r.space != space or r.quant == "bin":
            continue
        sc = s.scores(q, dim)[0]
        mean, std = float(sc.mean()), float(sc.std())
        order = np.argsort(-sc, kind="stable")[:k]
        top = [_hit(s, int(i), float(sc[i]), mean, std) for i in order]
        if probe is not None and probe[0] == key_of(s):
            for h in top:
                h["self"] = h["i"] == probe[1]
        out.append({"key": key_of(s), "id": r.id, "version": r.version_id.hex(), "part": s.part, "role": r.role, "modality": r.modality_name, "lang": r.lang,
                    "count": r.count, "min": float(sc.min()), "max": float(sc.max()), "mean": mean, "std": std, "top": top, "scores": sc if full else None})
    return out


def top_rows(titles: list[tuple[str, api.Title]], q, space: str, dim: int | None = None, k: int = 20, part: str | None = None,
             modality: str | None = None, probe: tuple[str, str, int] | None = None) -> list[dict]:
    """The `k` nearest rows over several titles (`(label, title)` pairs), best first; `probe = (label, key, row)` is left out."""
    cand = []
    for label, t in titles:
        for sec in score_title(t, q, space, dim, k + 1, full=False):
            if part is not None and sec["part"] != part or modality is not None and sec["modality"] != modality:
                continue
            for h in sec["top"]:
                if probe is not None and (label, sec["key"], h["i"]) == probe:
                    continue
                cand.append(h | {"entry": label, "key": sec["key"], "id": sec["id"], "version": sec["version"], "part": sec["part"], "role": sec["role"],
                                 "modality": sec["modality"]})
    cand.sort(key=lambda h: -h["score"])
    return cand[:k]


def similarity_matrix(sa: api.Section, sb: api.Section, dim: int | None = None, max_side: int = MATRIX_MAX_SIDE) -> tuple[np.ndarray, int, int]:
    """Cosine of every row of `sa` against every row of `sb` (one space): float32 [na', nb'] and the pooling steps. A side
    longer than `max_side` is max-pooled in blocks of `step` rows, so a diagonal stays visible. Two versions of the same
    content draw a diagonal whose slope and offset are their alignment."""
    if sa.raw.space != sb.raw.space:
        raise ValueError(f"sections live in different spaces ({sa.raw.space}, {sb.raw.space}); their vectors are not comparable")
    d = min(sa.raw.dim, sb.raw.dim, dim or 1 << 30)
    a, b = mrl(sa.vectors, d), mrl(sb.vectors, d)
    m = (a @ b.T).astype(np.float32)
    step_a, step_b = -(-m.shape[0] // max_side), -(-m.shape[1] // max_side)
    if step_a > 1:
        pad = (-m.shape[0]) % step_a
        m = np.pad(m, ((0, pad), (0, 0)), constant_values=-np.inf).reshape(-1, step_a, m.shape[1]).max(axis=1)
    if step_b > 1:
        pad = (-m.shape[1]) % step_b
        m = np.pad(m, ((0, 0), (0, pad)), constant_values=-np.inf).reshape(m.shape[0], -1, step_b).max(axis=2)
    return np.ascontiguousarray(m, dtype=np.float32), step_a, step_b


# --------------------------------------------------------------------------------------- the cloud
def cloud(t: api.Title, space: str | None = None, k: int = NEIGHBOURS) -> dict:
    """Every row of a title that lives in one vector space, as one cloud of points.

    Two things are computed and they must not be confused. The *picture* is a projection: the unit vectors, centred, on
    their three principal axes (PCA: deterministic, no parameter, nothing to install), scaled into [-1, 1]; `variance` says
    which share of the spread each axis keeps, and the rest is not in the picture. The *neighbours* are not read off the
    picture: for every row, its `k` nearest rows of each modality by cosine in the whole space (`nn` row numbers in the
    cloud, -1 where a modality has fewer rows; `ns` their cosines), so two points far apart on screen can be neighbours.

    Sections of several widths are compared at the narrowest (Matryoshka prefix, renormalized: SPEC 4.3). Bit-packed
    sections are left out, as everywhere scores are computed. `space=None` takes the space with the most rows."""
    secs = [s for s in ordered(t) if s.raw.quant != "bin" and s.count]
    per: dict[str, int] = {}
    for s in secs:
        per[s.raw.space] = per.get(s.raw.space, 0) + s.count
    if space is None and per:
        space = max(per, key=lambda sp: (per[sp], sp))
    secs = [s for s in secs if s.raw.space == space]
    secs.sort(key=lambda s: (MODALITY_ORDER.index(s.modality_name) if s.modality_name in MODALITY_ORDER else len(MODALITY_ORDER), s.raw.timeline, s.id, s.version_id))
    out: dict = {"space": space, "spaces": per, "n": 0, "k": 0, "dim": 0, "variance": [0.0, 0.0, 0.0], "modalities": [], "sections": [],
                 "xyz": np.zeros((0, 3), np.float32), "nn": np.zeros((0, 0, 0), np.int32), "ns": np.zeros((0, 0, 0), np.float32)}
    if not secs:
        return out
    d = min(s.raw.dim for s in secs)
    x = np.concatenate([mrl(np.asarray(s.vectors, dtype=np.float32), d) for s in secs]).astype(np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    x /= norm
    n = x.shape[0]
    mods = [m for m in MODALITY_ORDER if any(s.modality_name == m for s in secs)] + sorted({s.modality_name for s in secs} - set(MODALITY_ORDER))
    mod_of = np.concatenate([np.full(s.count, mods.index(s.modality_name), np.int32) for s in secs])

    # the picture: the three principal axes of the centred rows (eigenvectors of the d x d covariance)
    xc = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    w, v = np.linalg.eigh(xc.T @ xc)
    w = np.clip(w[::-1], 0.0, None)
    axes = v[:, ::-1][:, :3]
    axes = axes * np.where(axes[np.abs(axes).argmax(axis=0), np.arange(axes.shape[1])] < 0, -1.0, 1.0)      # a fixed sign: the largest component positive
    xyz = np.zeros((n, 3), np.float64)
    xyz[:, :axes.shape[1]] = xc @ axes
    top = float(np.abs(xyz).max())
    variance = [float(w[i] / w.sum()) if i < len(w) and w.sum() > 0 else 0.0 for i in range(3)]

    # the neighbours: per row and modality, the k best cosines in the whole space
    k = max(1, min(int(k), max(n - 1, 1)))
    nn = np.full((n, len(mods), k), -1, np.int32)
    ns = np.zeros((n, len(mods), k), np.float32)
    cols = [np.nonzero(mod_of == m)[0] for m in range(len(mods))]
    for a in range(0, n, CLOUD_BLOCK):
        b = min(a + CLOUD_BLOCK, n)
        sc = x[a:b] @ x.T
        sc[np.arange(b - a), np.arange(a, b)] = -np.inf               # a row is not its own neighbour
        for m, c in enumerate(cols):
            sub = sc[:, c]
            kk = min(k, len(c))
            idx = np.argpartition(-sub, kk - 1, axis=1)[:, :kk] if kk < len(c) else np.broadcast_to(np.arange(len(c)), (b - a, len(c)))
            val = np.take_along_axis(sub, idx, axis=1)
            order = np.argsort(-val, axis=1, kind="stable")
            idx, val = np.take_along_axis(idx, order, axis=1), np.take_along_axis(val, order, axis=1)
            ok = np.isfinite(val)
            nn[a:b, m, :kk] = np.where(ok, c[idx], -1)
            ns[a:b, m, :kk] = np.where(ok, val, 0.0)

    off = 0
    for s in secs:
        r = s.raw
        out["sections"].append({"key": key_of(s), "id": r.id, "version": r.version_id.hex(), "part": s.part, "role": r.role, "modality": r.modality_name,
                                "lang": r.lang, "count": r.count, "offset": off, "labels": s.texts})
        off += r.count
    return out | {"n": n, "k": k, "dim": d, "variance": variance, "modalities": mods, "xyz": (xyz / top if top > 0 else xyz).astype(np.float32), "nn": nn, "ns": ns}


def cloud_bytes(c: dict) -> bytes:
    """A cloud as one answer: a little-endian uint32 with the length of a JSON header, the header (padded with spaces to a
    multiple of 4 bytes, so the arrays that follow are aligned), then `xyz` float32 [n, 3], `nn` int32 [n, modalities, k]
    and `ns` float32 [n, modalities, k]."""
    import json
    head = json.dumps({k: v for k, v in c.items() if k not in ("xyz", "nn", "ns")}, ensure_ascii=False).encode("utf-8")
    head += b" " * ((-len(head)) % 4)
    return len(head).to_bytes(4, "little") + head + c["xyz"].astype("<f4").tobytes() + c["nn"].astype("<i4").tobytes() + c["ns"].astype("<f4").tobytes()


# --------------------------------------------------------------------------------------- structure
def _sig(s: api.Section) -> tuple:
    return (s.part, s.id, s.role, s.modality_name, s.lang)


def _match(a: api.Section, b: api.Section, same_version: bool) -> tuple[str | None, np.ndarray, np.ndarray]:
    """Pair the rows of two sections: by segment in the timeline part (version frames inside one version, axis frames between
    versions), by text in the title part, by position when a title-part section has no text and both have as many rows."""
    if a.raw.timeline and b.raw.timeline:
        ta, tb = (a.times, b.times) if same_version else (a.axis_times, b.axis_times)
        where = {}
        for j, seg in enumerate(map(tuple, tb.tolist())):
            where.setdefault(seg, j)
        pairs = [(i, where[seg]) for i, seg in enumerate(map(tuple, ta.tolist())) if seg in where]
        mode = "segment"
    elif not a.raw.timeline and not b.raw.timeline:
        xa, xb = a.texts, b.texts
        if xa and xb:
            where = {}
            for j, x in enumerate(xb):
                where.setdefault(x, j)
            pairs = [(i, where[x]) for i, x in enumerate(xa) if x in where]
            mode = "text"
        elif a.count == b.count:
            pairs, mode = [(i, i) for i in range(a.count)], "index"
        else:
            return None, np.empty(0, np.int64), np.empty(0, np.int64)
    else:
        return None, np.empty(0, np.int64), np.empty(0, np.int64)
    ia = np.array([p[0] for p in pairs], dtype=np.int64)
    ib = np.array([p[1] for p in pairs], dtype=np.int64)
    return mode, ia, ib


def compare_sections(a: api.Section, b: api.Section, same_title: bool) -> dict:
    """How two sections of two files relate, by the format's own rule (SPEC §2.7, §5.2): rows of the same key, version, part,
    modality, role, lang and non-zero `prep`, on the same segment (timeline) or with the same text (title part), are
    *duplicates*. The same rows stored under another quantization or width are the same information under another key
    (`same-source`: what `ene rewrite` produces). Anything else is a *variant*, and every variant is kept."""
    ra, rb = a.raw, b.raw
    same_version = same_title and ra.version_id == rb.version_id
    same_prep = bool(ra.prep) and ra.prep == rb.prep
    same_key = ra.key == rb.key
    mode, ia, ib = _match(a, b, same_version)
    out = {"a": key_of(a), "b": key_of(b), "match": mode, "matched": int(len(ia)), "only_a": a.count - int(len(set(ia.tolist()))),
           "only_b": b.count - int(len(set(ib.tolist()))), "same_version": same_version, "same_prep": same_prep, "same_key": same_key,
           "same_space": ra.space == rb.space, "cos_min": None, "cos_median": None, "cos_mean": None}
    if out["same_space"] and len(ia) and "bin" not in (ra.quant, rb.quant):
        d = min(ra.dim, rb.dim)
        c = np.einsum("ij,ij->i", mrl(a.vectors[ia], d), mrl(b.vectors[ib], d))
        out |= {"cos_min": float(c.min()), "cos_median": float(np.median(c)), "cos_mean": float(c.mean())}
    if not out["same_space"]:
        rel = "other-space"
    elif same_version and same_prep and mode in ("segment", "text") and len(ia):
        rel = "duplicate" if same_key else "same-source"
    else:
        rel = "variant"
    out["relation"] = rel
    return out


def structure_diff(items: list[tuple[str, api.Title]]) -> dict:
    """The structure of several titles side by side: versions and sections present in each, their keys and fingerprints, and
    how the sections of every other file relate to those of the first (`compare_sections`)."""
    labels = [label for label, _ in items]
    titles = [{"entry": label, "name": t.name, "title_id": t.title_id.hex(), "axis_fps": list(t.axis_fps), "versions": len(t.versions), "sections": len(t),
               "rows": sum(s.count for s in t), "duration_ms": float(ms(duration_axis_frames(t), t.axis_fps))} for label, t in items]
    same_title = len({t.title_id for _, t in items}) == 1

    vids: list[bytes] = []
    for _, t in items:
        vids += [v for v in t.versions if v not in vids]
    versions = []
    for vid in vids:
        per = [version_static(t, t.versions[vid]) if vid in t.versions else None for _, t in items]
        have = [p for p in per if p is not None]
        core = [(p["fps"], p["map_a"], p["map_b"], p["duration"], p["rev"], p["reference"], p["timeline"], p["source_hash"]) for p in have]
        versions.append({"id": vid.hex(), "per": per, "everywhere": len(have) == len(items), "same": all(c == core[0] for c in core)})

    sigs: list[tuple] = []
    cells: dict[tuple, list[list[api.Section]]] = {}
    for n, (_, t) in enumerate(items):
        for s in ordered(t):
            g = _sig(s)
            if g not in cells:
                cells[g] = [[] for _ in items]
                sigs.append(g)
            cells[g][n].append(s)
    sigs.sort(key=lambda g: (g[0] == "timeline", g[1]))
    sections, pairs = [], []
    for g in sigs:
        per = [[section_static(s) for s in cell] for cell in cells[g]]
        flat = [x for cell in per for x in cell]
        sections.append({"part": g[0], "id": g[1], "role": g[2], "modality": g[3], "lang": g[4], "per": per,
                         "everywhere": all(per), "same_key": len({(x["space"], x["quant"], x["dim"]) for x in flat}) == 1,
                         "same_prep": len({x["prep"] for x in flat}) == 1, "same_count": len({x["count"] for x in flat}) == 1})
        for n in range(1, len(items)):
            for a in cells[g][0]:
                for b in cells[g][n]:
                    pairs.append(compare_sections(a, b, items[0][1].title_id == items[n][1].title_id) |
                                 {"part": g[0], "id": g[1], "role": g[2], "modality": g[3], "lang": g[4], "entry_a": labels[0], "entry_b": labels[n]})
    return {"entries": labels, "titles": titles, "same_title": same_title, "versions": versions, "sections": sections, "pairs": pairs}
