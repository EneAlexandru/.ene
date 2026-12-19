"""The viewer's server: `create_app(paths)` -> FastAPI. The page is `eneview/web`; everything it shows is computed here.

  GET  /api/status                                   version, model state, ffmpeg, whether the client is this computer
  GET  /api/workspace                                the tree: folders -> files -> titles -> versions, sections, media
  POST /api/workspace/add | remove | rescan          {paths} | {path}                                   (this computer only)
  POST /api/dialog                                   {kind: folder | files | media} -> native dialog   (this computer only)
  GET  /api/fs?path=&kind=                           folders and .ene (or media) files of a directory  (this computer only)
  POST /api/upload                                   dropped .ene files (multipart `files`)            (this computer only)
  GET  /api/entry/{id}                               one title: versions, sections, packets, description, media
  GET  /api/entry/{id}/lanes                         the timeline: one lane per timeline section, spans in ms on the axis
  GET  /api/entry/{id}/rows?v=&s=&offset=&limit=     rows of a section as columns (frames, axis frames, ms, texts)
  GET  /api/entry/{id}/row?v=&s=&i=                  one row: span in every unit, provenance, vector facts, what overlaps it
  GET  /api/entry/{id}/cloud?space=&k=               every row of one space as points in 3D + each row's nearest rows (binary)
  GET  /api/similar?id=&v=&s=&i=&ids=&dim=&k=        that row's vector against every section of the entries `ids`
  GET  /api/nearest?id=&v=&s=&i=&ids=&k=&modality=   the nearest rows over the entries `ids` (default: the whole workspace)
  GET  /api/matrix?a=&av=&asec=&b=&bv=&bsec=&dim=    cosine matrix of two sections, float32 (X-Shape, X-Step, X-Range)
  GET  /api/diff?ids=                                structure of several titles side by side
  POST /api/search                                   form: q, image, audio, ids, dim, k (needs the model)
  POST /api/model/load                               load the embedding model (never done unasked)
  POST /api/entry/{id}/media                         {version, path | null}: locate a source file by hand (this computer only)
  POST /api/entry/{id}/media/verify                  {version}: sha256 of the located file against the version's source hash
  GET  /media/{id}/{v}/frame?f=|ms=&w=               one picture (JPEG) of a version's source
  GET  /media/{id}/{v}/wave?ms0=&ms1=&w=&h=          waveform (PNG) of a span
  GET  /media/{id}/{v}/audio?ms0=&ms1=               the sound of a span (AAC, a complete file)
  GET  /media/{id}/{v}/file                          the source file itself (Range), when the browser can play it
  GET  /media/{id}/{v}/stream?ms0=&ms1=&h=           the span transcoded on the fly (fragmented MP4: H.264 + AAC)

Media is served by entry id and version only, never by path, and only for files of the workspace. Routes that read the disk
or change the workspace answer only to this computer (Starlette gives the peer address; `FileResponse` serves Range requests,
`StreamingResponse` an iterator whose generator is closed when the client goes away).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import ene
from ene import container as C
from ene.quant import mrl

from . import __version__, explore, media
from .workspace import AUDIO_EXT, VIDEO_EXT, Entry, Workspace, home

WEB = Path(__file__).parent / "web"
BASE_CSS = Path(ene.__file__).parent / "webui" / "app.css"        # the tokens and components of the `ene serve` GUI
LOCAL = {"127.0.0.1", "::1", "localhost", "testclient"}
MAX_UPLOAD = 256 << 20
CLOUDS_KEPT = 6                  # clouds kept ready (one is rows x modalities x k x 8 bytes): bounds memory, not content

_DIALOG = r"""
import json, sys, tkinter
from tkinter import filedialog
kind, start = sys.argv[1], (sys.argv[2] or None)
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
if kind == "folder":
    r = filedialog.askdirectory(parent=root, title="Add a folder of .ene files", initialdir=start, mustexist=True)
    out = [r] if r else []
elif kind == "files":
    out = list(filedialog.askopenfilenames(parent=root, title="Add .ene files", initialdir=start, filetypes=[(".ene files", "*.ene"), ("All files", "*")]))
else:
    r = filedialog.askopenfilename(parent=root, title="Locate the source file", initialdir=start,
                                   filetypes=[("Media files", "*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.ts *.mpg *.mp3 *.m4a *.flac *.wav"), ("All files", "*")])
    out = [r] if r else []
root.destroy()
sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps(out))
"""


def _j(o):
    """JSON-safe: numpy -> lists / scalars; floats rounded to 4 decimals (scores), non-finite -> None."""
    if isinstance(o, np.ndarray):
        if o.dtype.kind == "f":
            return [None if not np.isfinite(v) else round(v, 4) for v in o.astype(np.float64).tolist()]
        return o.tolist()
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, dict):
        return {k: _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    return o


def _local(request: Request) -> bool:
    return (request.client.host if request.client else "") in LOCAL


def _need_local(request: Request) -> None:
    if not _local(request):
        raise HTTPException(403, "this route answers only to the computer the viewer runs on")


def fs_list(path: str | None, kind: str = "ene") -> dict:
    """Folders and matching files of a directory; without a path, the places to start from (drives, the home folder)."""
    if not path:
        places = [str(Path.home())]
        places += list(os.listdrives()) if hasattr(os, "listdrives") else ["/"]
        return {"path": "", "parent": None, "dirs": [{"name": p, "path": p} for p in places], "files": []}
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(p):
        raise HTTPException(404, f"not a folder: {p}")
    want = {".ene"} if kind == "ene" else VIDEO_EXT | AUDIO_EXT
    dirs, files = [], []
    try:
        with os.scandir(p) as it:
            for e in it:
                try:
                    if e.is_dir():
                        if not e.name.startswith((".", "$")):
                            dirs.append({"name": e.name, "path": e.path})
                    elif os.path.splitext(e.name)[1].lower() in want:
                        files.append({"name": e.name, "path": e.path, "bytes": e.stat().st_size})
                except OSError:
                    continue
    except OSError as e:
        raise HTTPException(403, f"cannot read {p}: {e.strerror}") from e
    parent = os.path.dirname(p)
    return {"path": p, "parent": parent if parent != p else "", "dirs": sorted(dirs, key=lambda d: d["name"].lower()),
            "files": sorted(files, key=lambda f: f["name"].lower())}


class _PageFiles(StaticFiles):
    """The page's own scripts and styles, always revalidated: without this a browser goes on running the modules it cached
    (heuristic freshness from Last-Modified) after the package is updated, some of them old and some new."""

    def file_response(self, *args, **kwargs):
        r = super().file_response(*args, **kwargs)
        r.headers["Cache-Control"] = "no-cache"
        return r


def create_app(paths=(), *, state_file: str | os.PathLike | None = None, home_dir: str | os.PathLike | None = None) -> FastAPI:
    """`paths`: folders and `.ene` files to start with. `state_file`: where the workspace is remembered (None: nowhere).
    `home_dir`: the cache and the dropped files (default: `workspace.home()`)."""
    hd = Path(home_dir) if home_dir else home()
    ws = Workspace(state_file, upload_dir=hd / "dropped")
    md = media.Media(hd / "cache")
    if paths:
        ws.add([str(p) for p in paths], scan=False)
    ws.scan()
    from ene.serve import Model                     # lazy wrapper: torch is imported only when the model is asked for
    model = Model()
    dialog_lock = threading.Lock()
    clouds: dict[tuple, bytes] = {}
    app = FastAPI(title="eneview", version=__version__)
    app.state.ws, app.state.media, app.state.model = ws, md, model

    def entry(eid: str) -> Entry:
        try:
            return ws.get(eid)
        except KeyError:
            raise HTTPException(404, "unknown entry") from None

    def section(e: Entry, v: str | None, s: str):
        try:
            return e.section(v or None, s)
        except KeyError as err:
            raise HTTPException(404, str(err.args[0])) from None

    def entries(ids: str | None, default: list[Entry]) -> list[Entry]:
        if not ids:
            return default
        return [entry(x) for x in ids.split(",") if x]

    # ------------------------------------------------------------------ page
    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

    @app.get("/static/base.css")
    def base_css():
        return FileResponse(BASE_CSS, media_type="text/css; charset=utf-8", headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status(request: Request):
        return {"version": __version__, "ene": ene.__version__, "titles": len(ws.entries), "local": _local(request), "ffmpeg": media.have_ffmpeg(),
                "home": str(hd), "persistent": ws.state_file is not None, "model": model.info()}

    # ------------------------------------------------------------------ workspace
    @app.get("/api/workspace")
    def workspace():
        return _j(ws.tree())

    @app.post("/api/workspace/add")
    def workspace_add(request: Request, body: dict = Body(...)):
        _need_local(request)
        refused = ws.add([str(p) for p in body.get("paths") or []])
        return _j({"refused": refused, "tree": ws.tree()})

    @app.post("/api/workspace/remove")
    def workspace_remove(request: Request, body: dict = Body(...)):
        _need_local(request)
        ws.remove(str(body.get("path") or ""))
        return _j(ws.tree())

    @app.post("/api/workspace/rescan")
    def workspace_rescan(request: Request):
        _need_local(request)
        ws.scan()
        return _j(ws.tree())

    @app.post("/api/dialog")
    def dialog(request: Request, body: dict = Body(...)):
        _need_local(request)
        kind = body.get("kind")
        if kind not in ("folder", "files", "media"):
            raise HTTPException(400, "kind is folder, files or media")
        if not dialog_lock.acquire(blocking=False):
            raise HTTPException(409, "a dialog is already open")
        try:
            r = subprocess.run([sys.executable, "-c", _DIALOG, kind, str(body.get("start") or "")], capture_output=True, text=True, encoding="utf-8", timeout=600)
        except subprocess.TimeoutExpired:
            raise HTTPException(408, "the dialog was left open too long") from None
        finally:
            dialog_lock.release()
        if r.returncode != 0:
            raise HTTPException(500, "no native dialog on this system: " + (r.stderr.strip().splitlines() or ["tkinter failed"])[-1])
        return {"paths": [os.path.normpath(p) for p in json.loads(r.stdout or "[]")]}

    @app.get("/api/fs")
    def fs(request: Request, path: str | None = None, kind: str = "ene"):
        _need_local(request)
        return fs_list(path, kind)

    @app.post("/api/upload")
    async def upload(request: Request, files: list[UploadFile] = File(...)):
        _need_local(request)
        ws.upload_dir.mkdir(parents=True, exist_ok=True)
        added, refused = [], []
        for up in files:
            data = await up.read(MAX_UPLOAD + 1)
            name = os.path.basename((up.filename or "dropped.ene").replace("\\", "/"))
            if len(data) > MAX_UPLOAD or data[:4] != C.MAGIC or not name.lower().endswith(".ene"):
                refused.append(name)
                continue
            p = ws.upload_dir / f"{hashlib.sha1(data).hexdigest()[:12]}-{name}"
            if not p.exists():
                p.write_bytes(data)
            added.append(str(p))
        if added:
            await run_in_threadpool(ws.add, added)
        return _j({"added": added, "refused": refused, "tree": ws.tree()})

    # ------------------------------------------------------------------ one title
    @app.get("/api/entry/{eid}")
    def entry_detail(eid: str):
        return _j(entry(eid).detail())

    @app.get("/api/entry/{eid}/lanes")
    def entry_lanes(eid: str):
        e = entry(eid)
        return _j({"id": e.id, "duration_ms": e.static["duration_ms"], "lanes": explore.lanes(e.title)})

    @app.get("/api/entry/{eid}/rows")
    def entry_rows(eid: str, s: str, v: str | None = None, offset: int = 0, limit: int | None = None):
        return _j(explore.rows(section(entry(eid), v, s), offset, limit))

    @app.get("/api/entry/{eid}/row")
    def entry_row(eid: str, s: str, i: int, v: str | None = None):
        e = entry(eid)
        sec = section(e, v, s)
        if not 0 <= i < sec.count:
            raise HTTPException(404, f"row {i} of {sec.count}")
        t = e.title
        return _j(explore.row_detail(t, sec, i) | {"entry": e.id, "overlapping": explore.overlapping(t, sec, i)})

    @app.get("/api/entry/{eid}/cloud")
    def entry_cloud(eid: str, space: str | None = None, k: int = explore.NEIGHBOURS):
        e = entry(eid)
        if k < 1:
            raise HTTPException(400, "k is at least 1")
        key = (e.id, e.mtime, e.size, space or "", k)
        if key not in clouds:
            while len(clouds) >= CLOUDS_KEPT:
                clouds.pop(next(iter(clouds)))
            clouds[key] = explore.cloud_bytes(explore.cloud(e.title, space or None, k))
        return Response(clouds[key], media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    def _probe(eid: str, v: str | None, s: str, i: int, dim: int | None):
        e = entry(eid)
        sec = section(e, v, s)
        if not 0 <= i < sec.count:
            raise HTTPException(404, f"row {i} of {sec.count}")
        q = np.asarray(sec.vectors[i], dtype=np.float32)
        return e, sec, (mrl(q[None, :], dim)[0] if dim and dim < q.shape[0] else q)

    @app.get("/api/similar")
    def similar(id: str, s: str, i: int, v: str | None = None, ids: str | None = None, dim: int | None = None, k: int = 8, full: bool = True):  # noqa: A002
        e, sec, q = _probe(id, v, s, i, dim)
        k = max(1, min(k, 100))
        out = [{"entry": x.id, "sections": explore.score_title(x.title, q, sec.raw.space, dim, k, full, (explore.key_of(sec), i) if x is e else None)}
               for x in entries(ids, [e])]
        return _j({"probe": {"entry": e.id, "key": explore.key_of(sec), "i": i, "space": sec.raw.space, "dim": int(q.shape[0])}, "entries": out})

    @app.get("/api/nearest")
    def nearest(id: str, s: str, i: int, v: str | None = None, ids: str | None = None, dim: int | None = None, k: int = 20,  # noqa: A002
                modality: str | None = None, part: str | None = None):
        e, sec, q = _probe(id, v, s, i, dim)
        pool = entries(ids, list(ws.entries.values()))
        hits = explore.top_rows([(x.id, x.title) for x in pool], q, sec.raw.space, dim, max(1, min(k, 200)), part or None, modality or None,
                                (e.id, explore.key_of(sec), i))
        names = {x.id: x.static["name"] for x in pool}
        return _j({"probe": {"entry": e.id, "key": explore.key_of(sec), "i": i, "space": sec.raw.space}, "searched": len(pool),
                   "hits": [h | {"name": names.get(h["entry"])} for h in hits]})

    @app.get("/api/matrix")
    def matrix(a: str, asec: str, b: str, bsec: str, av: str | None = None, bv: str | None = None, dim: int | None = None):
        sa, sb = section(entry(a), av, asec), section(entry(b), bv, bsec)
        try:
            m, step_a, step_b = explore.similarity_matrix(sa, sb, dim)
        except ValueError as err:
            raise HTTPException(400, str(err)) from None
        fin = m[np.isfinite(m)]
        lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 0.0)
        return Response(np.nan_to_num(m, neginf=lo).astype("<f4").tobytes(), media_type="application/octet-stream",
                        headers={"X-Shape": f"{m.shape[0]}x{m.shape[1]}", "X-Step": f"{step_a}x{step_b}", "X-Range": f"{lo:.6f},{hi:.6f}",
                                 "X-Rows": f"{sa.count}x{sb.count}"})

    @app.get("/api/diff")
    def diff(ids: str):
        es = entries(ids, [])
        if len(es) < 2:
            raise HTTPException(400, "give at least two entries")
        return _j(explore.structure_diff([(x.id, x.title) for x in es]))

    # ------------------------------------------------------------------ the model, on request only
    @app.post("/api/model/load")
    def model_load():
        model.start_preload()
        return model.info()

    @app.post("/api/search")
    async def search(q: str | None = Form(None), ids: str | None = Form(None), dim: int | None = Form(None), k: int = Form(8),
                     image: UploadFile | None = File(None), audio: UploadFile | None = File(None)):
        img = await image.read() if image else None
        aud = await audio.read() if audio else None
        return await run_in_threadpool(_search, q, ids, dim, max(1, min(k, 50)), img, aud)

    def _search(q, ids, dim, k, img, aud):
        if model.state != "loaded" and getattr(model.embed_query, "__self__", None) is model:
            raise HTTPException(409, "the embedding model is not loaded: load it first (POST /api/model/load)")
        qv, qinfo = model.embed_query((q or "").strip() or None, img or None, aud or None)
        qv = np.asarray(qv, dtype=np.float32)
        space = qinfo.get("space") or getattr(model.embedder, "space_id", None)
        if dim and dim < qv.shape[0]:
            qv = mrl(qv[None, :], dim)[0]
        pool = entries(ids, list(ws.entries.values()))
        out = []
        for x in pool:
            spaces = {s["space"] for s in x.static["sections"]}
            sp = space if space in spaces else (next(iter(spaces)) if space is None and len(spaces) == 1 else space)
            out.append({"entry": x.id, "sections": explore.score_title(x.title, qv, sp, dim, k, True) if sp else []})
        return _j({"query": qinfo | {"dim": int(qv.shape[0]), "k": k, "text": q, "space": space}, "entries": out})

    # ------------------------------------------------------------------ media
    @app.post("/api/entry/{eid}/media")
    def media_set(request: Request, eid: str, body: dict = Body(...)):
        _need_local(request)
        entry(eid)
        try:
            m = ws.set_media(eid, str(body.get("version") or ""), body.get("path") or None)
        except FileNotFoundError as err:
            raise HTTPException(404, f"no such file: {err}") from None
        return _j({"media": m, "entry": ws.get(eid).summary()})

    @app.post("/api/entry/{eid}/media/verify")
    def media_verify(request: Request, eid: str, body: dict = Body(...)):
        _need_local(request)
        entry(eid)
        try:
            return _j(ws.verify_media(eid, str(body.get("version") or "")))
        except KeyError as err:
            raise HTTPException(404, str(err.args[0])) from None

    def source(eid: str, v: str) -> tuple[dict, dict]:
        e = entry(eid)
        m = e.media.get(v)
        ver = next((x for x in e.static["versions"] if x["id"] == v), None)
        if ver is None:
            raise HTTPException(404, "unknown version")
        if not m or not m.get("path") or not os.path.isfile(m["path"]):
            raise HTTPException(404, "no source file for this version")
        return m, ver

    def _fps(ver: dict) -> tuple[int, int]:
        return (ver["fps"][0], ver["fps"][1]) if ver["fps"][0] else (25, 1)

    @app.get("/media/{eid}/{v}/frame")
    def media_frame(eid: str, v: str, f: int | None = None, ms: float | None = None, w: int = 320):
        m, ver = source(eid, v)
        if not m["has_video"]:
            raise HTTPException(404, "this source has no picture")
        fps = _fps(ver)
        if f is None:                                   # a time on the version's clock: the frame shown at that moment
            f = int(max(ms or 0.0, 0.0) * fps[0] / (1000.0 * fps[1]) + 1e-6)
        t = media.frame_time(f, fps)
        try:
            data = md.frame(m["path"], t, max(64, min(int(w), 1920)))
        except media.MediaError as err:
            raise HTTPException(404, f"frame unavailable: {err}") from None
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    @app.get("/media/{eid}/{v}/wave")
    def media_wave(eid: str, v: str, ms0: float, ms1: float, w: int = 600, h: int = 80):
        m, _ = source(eid, v)
        if not m["has_audio"]:
            raise HTTPException(404, "this source has no sound")
        try:
            data = md.wave(m["path"], ms0 / 1000.0, ms1 / 1000.0, max(100, min(w, 4000)), max(20, min(h, 400)))
        except media.MediaError as err:
            raise HTTPException(404, f"waveform unavailable: {err}") from None
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/media/{eid}/{v}/audio")
    def media_audio(eid: str, v: str, ms0: float, ms1: float):
        m, _ = source(eid, v)
        if not m["has_audio"]:
            raise HTTPException(404, "this source has no sound")
        if ms1 - ms0 > 3600_000:
            raise HTTPException(400, "a sound clip is at most an hour long")
        try:
            p = md.audio(m["path"], ms0 / 1000.0, ms1 / 1000.0)
        except media.MediaError as err:
            raise HTTPException(404, f"sound unavailable: {err}") from None
        return FileResponse(p, media_type="audio/mp4")

    @app.get("/media/{eid}/{v}/file")
    def media_file(eid: str, v: str):
        m, _ = source(eid, v)
        return FileResponse(m["path"], media_type=media.MIME.get(os.path.splitext(m["path"])[1].lower(), "application/octet-stream"))

    @app.get("/media/{eid}/{v}/stream")
    async def media_stream(eid: str, v: str, ms0: float = 0.0, ms1: float | None = None, h: int = media.STREAM_HEIGHT):
        m, ver = source(eid, v)
        fps = _fps(ver)
        try:
            half = 0.5 * fps[1] / fps[0]                 # half a frame early and half a frame long: frames f0 .. f1 - 1 exactly (media.py)
            t0 = max(0.0, ms0 / 1000.0 - half)
            t1 = None if ms1 is None else t0 + max(ms1 - ms0, 0.0) / 1000.0 + half
            it = await run_in_threadpool(md.stream, m["path"], t0, t1, fps[0] / fps[1], max(144, min(h, 2160)))
        except media.MediaError as err:
            raise HTTPException(503, str(err)) from None

        async def body():
            try:
                while True:
                    chunk = await run_in_threadpool(next, it, None)
                    if chunk is None:
                        break
                    yield chunk
            finally:
                await run_in_threadpool(it.close)

        return StreamingResponse(body(), media_type="video/mp4", headers={"Cache-Control": "no-store"})

    app.mount("/static", _PageFiles(directory=WEB), name="static")
    return app


def serve(paths: list[str], host: str = "127.0.0.1", port: int = 8766, open_browser: bool = True, fresh: bool = False) -> None:
    import uvicorn
    hd = home()
    app = create_app(paths, state_file=None if fresh else hd / "workspace.json", home_dir=hd)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    print(f"[eneview] {url}  ({len(app.state.ws.entries)} title(s) in the workspace; state and cache in {hd})")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("[eneview] listening beyond this computer: the workspace can be read by anyone who reaches this port; it can be changed only from here")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    t0 = time.time()
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        app.state.ws.close()
        print(f"[eneview] stopped after {time.time() - t0:.0f} s")
