"""The workspace: the folders and files the viewer was given, the titles found in them, and where their films are.

One *entry* per (file, title): a `.ene` file normally holds one title, and `cat a.ene b.ene` holds several (SPEC §3.1). The
source file belongs to a *version* (SPEC §2.2), so media is located per version: the file named in the description next to
the `.ene`, else a video with the `.ene`'s own stem, else a file of that name anywhere under the workspace folders, else
wherever the user pointed. A size that differs from the description's `size_bytes` is reported, never refused: the user may
hold another encode of the same film.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path

from ene import api

from . import explore, media

VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".wmv", ".flv"}
AUDIO_EXT = {".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus", ".aac", ".wma"}
SKIP_DIRS = {".venv", ".git", "__pycache__", "node_modules", ".cache", "$RECYCLE.BIN", "System Volume Information"}
OPEN_FILES = 48                  # `.ene` files kept open at once (each is a few MiB read whole)


def home() -> Path:
    """Where the viewer keeps its state and its cache: `%LOCALAPPDATA%/eneview`, `~/.cache/eneview` elsewhere."""
    if os.environ.get("ENEVIEW_HOME"):
        return Path(os.environ["ENEVIEW_HOME"])
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "eneview"


def _norm(p: str) -> str:
    return os.path.normpath(os.path.abspath(p))


def _fid(path: str) -> str:
    return hashlib.sha1(os.path.normcase(_norm(path)).encode("utf-8")).hexdigest()[:10]


class Entry:
    """One title of one file, as scanned: its static description (no vectors) and the media of each version."""

    def __init__(self, ws: "Workspace", path: str, title_id: bytes, group: str, stat: os.stat_result, static: dict, packets: list[dict]):
        self.ws, self.path, self.title_id, self.group = ws, path, title_id, group
        self.id = f"{_fid(path)}-{title_id.hex()[:6]}"
        self.mtime, self.size = stat.st_mtime, stat.st_size
        self.static, self.packets = static, packets
        self.media: dict[str, dict] = {}

    @property
    def title(self) -> api.Title:
        return self.ws.open(self.path).titles[self.title_id]

    def section(self, version: str | None, sid: str) -> api.Section:
        t = self.title
        try:
            return t.section(sid, bytes.fromhex(version) if version else None)
        except (KeyError, ValueError) as e:
            raise KeyError(f"no section {sid!r}" + (f" in version {version}" if version else "")) from e

    def play_version(self) -> str | None:
        """The version a whole-title player plays: the reference when it has media, else the first version that has."""
        vs = self.static["versions"]
        for v in sorted(vs, key=lambda v: not v["reference"]):
            if self.media.get(v["id"], {}).get("path"):
                return v["id"]
        return None

    def summary(self) -> dict:
        s = self.static
        return {"id": self.id, "path": self.path, "file": os.path.basename(self.path), "group": self.group, "bytes": self.size, "mtime": self.mtime,
                "name": s["name"] or os.path.splitext(os.path.basename(self.path))[0], "year": s["year"], "kind": s["kind"], "ids": s["ids"],
                "title_id": s["title_id"], "axis_fps": s["axis_fps"], "duration_ms": s["duration_ms"], "n_rows": s["n_rows"],
                "hash_ok": all(p["hash_ok"] for p in self.packets), "play_version": self.play_version(),
                "versions": [v | {"media": self.media.get(v["id"]) or {"path": None, "note": "no source file"}} for v in s["versions"]],
                "sections": [{k: x[k] for k in ("key", "id", "version", "part", "role", "modality", "lang", "count", "space", "dim", "quant")} for x in s["sections"]]}

    def detail(self) -> dict:
        return self.summary() | {"sections": self.static["sections"], "packets": self.packets, "spaces": self.static["spaces"],
                                 "description": self.title.description}


class Workspace:
    """Folders (scanned recursively) and single files; `state_file=None` keeps nothing between runs."""

    def __init__(self, state_file: str | os.PathLike | None = None, upload_dir: str | os.PathLike | None = None):
        self.state_file = Path(state_file) if state_file else None
        self.upload_dir = Path(upload_dir) if upload_dir else None
        self.items: list[dict] = []                    # {"path", "kind": "dir" | "file"}
        self.located: dict[str, str] = {}              # "<ene path>|<version hex>" -> media path chosen by hand
        self.entries: dict[str, Entry] = {}
        self.errors: list[dict] = []
        self.lock = threading.RLock()
        self._open: OrderedDict[str, api.EneFile] = OrderedDict()
        self._videos: dict[str, list[str]] = {}
        if self.state_file and self.state_file.is_file():
            try:
                st = json.loads(self.state_file.read_text(encoding="utf-8"))
                self.items = [i for i in st.get("items", []) if isinstance(i, dict) and i.get("path")]
                self.located = dict(st.get("located") or {})
            except (OSError, ValueError):
                pass

    # ---------------------------------------------------------------- state
    def save(self) -> None:
        if self.state_file is None:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"items": self.items, "located": self.located}, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_file)

    def add(self, paths: list[str], scan: bool = True) -> list[str]:
        """Add folders and `.ene` files; returns the paths that were refused (missing, or not a folder / `.ene` file)."""
        refused = []
        with self.lock:
            have = {os.path.normcase(i["path"]) for i in self.items}
            for p in paths:
                p = _norm(os.path.expanduser(p.strip().strip('"')))
                kind = "dir" if os.path.isdir(p) else "file" if os.path.isfile(p) and p.lower().endswith(".ene") else None
                if kind is None:
                    refused.append(p)
                elif os.path.normcase(p) not in have:
                    self.items.append({"path": p, "kind": kind})
                    have.add(os.path.normcase(p))
            self.save()
        if scan:
            self.scan()
        return refused

    def remove(self, path: str) -> None:
        with self.lock:
            key = os.path.normcase(_norm(path))
            self.items = [i for i in self.items if os.path.normcase(i["path"]) != key]
            self.save()
        self.scan()

    # ---------------------------------------------------------------- files
    def open(self, path: str) -> api.EneFile:
        with self.lock:
            f = self._open.get(path)
            if f is None:
                f = self._open[path] = api.EneFile(path, verify=False)
                while len(self._open) > OPEN_FILES:
                    _, old = self._open.popitem(last=False)
                    old.close()
            else:
                self._open.move_to_end(path)
            return f

    def close(self) -> None:
        with self.lock:
            for f in self._open.values():
                f.close()
            self._open.clear()

    def _forget(self, path: str) -> None:
        f = self._open.pop(path, None)
        if f is not None:
            f.close()

    def _is_upload(self, path: str) -> bool:
        return self.upload_dir is not None and Path(path).parent == self.upload_dir

    # ---------------------------------------------------------------- scan
    def scan(self) -> None:
        with self.lock:
            files: list[tuple[str, str]] = []           # (path, group)
            videos: dict[str, list[str]] = {}
            for item in self.items:
                p = item["path"]
                if item["kind"] == "file":
                    if os.path.isfile(p):
                        files.append((p, "dropped" if self._is_upload(p) else os.path.dirname(p)))
                    continue
                for dp, dns, fns in os.walk(p):
                    dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
                    for fn in sorted(fns):
                        ext = os.path.splitext(fn)[1].lower()
                        if ext == ".ene":
                            files.append((os.path.join(dp, fn), p))
                        elif ext in VIDEO_EXT or ext in AUDIO_EXT:
                            videos.setdefault(fn.lower(), []).append(os.path.join(dp, fn))
            self._videos = videos
            old = {(e.path, e.title_id): e for e in self.entries.values()}
            found: dict[str, Entry] = {}
            errors, seen = [], set()
            for path, group in files:
                key = os.path.normcase(path)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    st = os.stat(path)
                    kept = [e for (p, _), e in old.items() if p == path and e.mtime == st.st_mtime and e.size == st.st_size]
                    if kept:
                        for e in kept:
                            e.group = group
                            found[e.id] = e
                    else:
                        self._forget(path)
                        for e in self._read(path, group, st):
                            found[e.id] = e
                except Exception as e:  # noqa: BLE001 - a broken file must not hide the others
                    errors.append({"path": path, "error": f"{type(e).__name__}: {e}"})
            for path in {e.path for e in self.entries.values()} - {e.path for e in found.values()}:
                self._forget(path)
            self.entries, self.errors = found, errors
            for e in found.values():
                self._locate(e)

    def _read(self, path: str, group: str, st: os.stat_result) -> list[Entry]:
        f = self.open(path)
        packets = [{"index": pk.index, "offset": pk.offset, "length": pk.length, "versions": len(pk.versions), "sections": len(pk.sections),
                    "hash_ok": bool(pk.verify()), "one_block": pk.one_block, "description": pk.desc_len > 0, "title_id": pk.title_id.hex()} for pk in f.packets]
        return [Entry(self, path, tid, group, st, explore.title_static(t), [p for p in packets if p["title_id"] == tid.hex()]) for tid, t in f.titles.items()]

    # ---------------------------------------------------------------- media
    def _locate(self, e: Entry) -> None:
        e.media = {}
        timeline = [v for v in e.static["versions"] if v["timeline"]]
        d = None if self._is_upload(e.path) else os.path.dirname(e.path)
        stem = os.path.splitext(os.path.basename(e.path))[0]
        for v in e.static["versions"]:
            src = v["source"]
            name, path, note = src.get("filename"), None, ""
            by_hand = self.located.get(f"{e.path}|{v['id']}")
            if by_hand and os.path.isfile(by_hand):
                path, note = by_hand, "located by hand"
            elif d and name and os.path.isfile(os.path.join(d, name)):
                path, note = os.path.join(d, name), "next to the .ene"
            elif d and (name or v["timeline"]) and len(timeline) <= 1:
                for fn in sorted(os.listdir(d)):
                    if os.path.splitext(fn)[1].lower() in VIDEO_EXT and os.path.splitext(fn)[0] == stem:
                        path, note = os.path.join(d, fn), "same name as the .ene"
                        break
            if path is None and name:
                cands = self._videos.get(name.lower()) or []
                size = src.get("size_bytes")
                exact = [c for c in cands if size and os.path.getsize(c) == size]
                if exact or cands:
                    path, note = (exact or cands)[0], "found under a workspace folder"
            if path is None:
                if name or v["timeline"]:
                    e.media[v["id"]] = {"path": None, "note": f"missing: {name}" if name else "no source file named", "wanted": name}
                continue
            e.media[v["id"]] = self._media_info(path, src, note)

    def _media_info(self, path: str, src: dict, note: str) -> dict:
        size = os.path.getsize(path)
        if not (src.get("video") or src.get("audio")):
            try:
                from ene import probe
                src = probe.source_dict(path, full_hash=False)
            except Exception:  # noqa: BLE001 - ffprobe missing or an unreadable file: play it through the transcoder
                src = {}
        video = src.get("video") or {}
        return {"path": path, "note": note, "bytes": size, "size_match": None if not src.get("size_bytes") else src["size_bytes"] == size,
                "hash_match": None, "mode": media.playability(src, path), "has_video": bool(video), "has_audio": bool(src.get("audio")),
                "width": video.get("width"), "height": video.get("height"), "video_codec": video.get("codec"),
                "audio_codec": (src.get("audio") or [{}])[0].get("codec")}

    def set_media(self, entry_id: str, version: str, path: str | None) -> dict:
        """Point a version at a media file chosen by hand (None forgets the choice); returns the entry's media of that version."""
        with self.lock:
            e = self.entries[entry_id]
            key = f"{e.path}|{version}"
            if path:
                path = _norm(path)
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                self.located[key] = path
            else:
                self.located.pop(key, None)
            self.save()
            self._locate(e)
            return e.media.get(version) or {"path": None}

    def verify_media(self, entry_id: str, version: str) -> dict:
        """Hash the located file and compare with the version record's `source_hash` (the first 16 bytes of its sha256)."""
        e = self.entries[entry_id]
        m = e.media.get(version)
        v = next((v for v in e.static["versions"] if v["id"] == version), None)
        if not m or not m.get("path") or v is None:
            raise KeyError("no media for this version")
        if not v["source_hash"]:
            m["hash_match"] = None
            return m | {"hash_note": "the version record carries no source hash"}
        m["hash_match"] = media.sha256_prefix(m["path"]).hex() == v["source_hash"]
        return m

    # ---------------------------------------------------------------- views
    def tree(self) -> dict:
        with self.lock:
            groups: dict[str, list[dict]] = {i["path"]: [] for i in self.items if i["kind"] == "dir"}
            for e in sorted(self.entries.values(), key=lambda e: (e.static["name"] or "").lower()):
                groups.setdefault(e.group, []).append(e.summary())
            removable = {i["path"] for i in self.items}
            return {"groups": [{"path": g, "removable": g in removable, "entries": es,
                                "files": sorted({x["path"] for x in es if x["path"] in removable})} for g, es in groups.items()],
                    "items": self.items, "errors": self.errors, "titles": len(self.entries)}

    def get(self, entry_id: str) -> Entry:
        with self.lock:
            e = self.entries.get(entry_id)
        if e is None:
            raise KeyError(f"unknown entry {entry_id}")
        return e
