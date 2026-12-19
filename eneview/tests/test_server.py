"""The viewer's server (eneview/server.py) on synthetic files: the workspace and the four ways files get into it, rows, the
inspector, nearest rows, the matrix, the structure comparison, the query route with a stub in place of the model, and the
media routes on a synthetic clip in which every frame has its own grey level.

Run: uv run pytest eneview/tests/test_server.py
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import ene  # noqa: E402
from eneview import media as M  # noqa: E402
from eneview.server import create_app, fs_list  # noqa: E402
from eneview.tests import synth  # noqa: E402
from eneview.workspace import Workspace  # noqa: E402

FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _app(d, *paths, state=None):
    return create_app(paths, state_file=state, home_dir=os.path.join(d, "home"))


def test_workspace_and_rows():
    with tempfile.TemporaryDirectory() as d:
        lib = os.path.join(d, "lib")
        os.makedirs(os.path.join(lib, "sub"))
        pa, pb = os.path.join(lib, "a.ene"), os.path.join(lib, "sub", "b.ene")
        x = synth.make_reference(pa)
        synth.make_rerender(pb, x)
        open(os.path.join(lib, "broken.ene"), "wb").write(b"not an ene file at all" * 8)
        app = _app(d, lib)
        c = TestClient(app)

        r = c.get("/"); assert r.status_code == 200 and "<title>.ene viewer</title>" in r.text
        assert c.get("/static/main.js").status_code == 200 and "--accent" in c.get("/static/base.css").text
        st = c.get("/api/status").json()
        assert st["titles"] == 2 and st["local"] and st["model"]["state"] == "not loaded" and not st["persistent"], st

        tree = c.get("/api/workspace").json()
        assert tree["titles"] == 2 and len(tree["groups"]) == 1 and tree["groups"][0]["path"] == lib and tree["groups"][0]["removable"]
        assert len(tree["errors"]) == 1 and tree["errors"][0]["path"].endswith("broken.ene")
        ea, eb = sorted(tree["groups"][0]["entries"], key=lambda e: e["file"])
        assert (ea["file"], ea["name"], ea["n_rows"], ea["hash_ok"], ea["duration_ms"]) == ("a.ene", "Synthetic", 26, True, 120000)
        assert ea["versions"][0]["media"]["path"] is None and ea["versions"][0]["media"]["wanted"] == "clip.mp4" and ea["play_version"] is None
        assert [s["id"] for s in ea["sections"]] == ["tag", "title", "cue.ron", "frame", "video"] and ea["title_id"] == eb["title_id"] and ea["id"] != eb["id"]
        A, B = ea["id"], eb["id"]

        det = c.get(f"/api/entry/{A}").json()
        assert det["description"]["title"]["name"] == "Synthetic" and det["packets"][0]["hash_ok"] and det["sections"][4]["prep_object"] == synth.P_VIDEO
        assert c.get("/api/entry/nope").status_code == 404
        ln = c.get(f"/api/entry/{A}/lanes").json()
        assert [x_["id"] for x_ in ln["lanes"]] == ["cue.ron", "frame", "video"] and ln["lanes"][2]["t1"][0] == 12000 and ln["duration_ms"] == 120000
        assert [x_["instant"] for x_ in ln["lanes"]] == [False, True, False] and ln["lanes"][1]["f0"][:2] == [10, 260]

        r = c.get(f"/api/entry/{A}/cloud", params={"k": 3})                                # the cloud: a JSON header, then three arrays
        hl = int.from_bytes(r.content[:4], "little")
        head = json.loads(r.content[4:4 + hl])
        assert r.status_code == 200 and (head["n"], head["k"], head["dim"]) == (26, 3, 768) and head["modalities"] == ["video", "image", "text", "mixed"]
        assert len(r.content) == 4 + hl + 26 * 12 + 2 * 26 * 4 * 3 * 4 and [s_["id"] for s_ in head["sections"]] == ["video", "frame", "tag", "cue.ron", "title"]
        nn = np.frombuffer(r.content, "<i4", 26 * 4 * 3, 4 + hl + 26 * 12).reshape(26, 4, 3)
        assert nn.max() < 26 and (nn[:, 0] >= 0).all() and all(i not in nn[i] for i in range(26))
        assert c.get(f"/api/entry/{A}/cloud", params={"k": 3}).content == r.content and c.get(f"/api/entry/{A}/cloud", params={"k": 0}).status_code == 400
        none = c.get(f"/api/entry/{A}/cloud", params={"space": "nope"}).content           # a space the title has no row in: an empty cloud
        assert json.loads(none[4:4 + int.from_bytes(none[:4], "little")])["n"] == 0
        assert c.get("/static/space.js").status_code == 200

        r = c.get(f"/api/entry/{B}/rows", params={"s": "video"}).json()
        assert r["f0"][:2] == [0, 360] and r["a0"][:2] == [0, 300] and r["t0"][:2] == [0, 12000] and r["count"] == 7
        r = c.get(f"/api/entry/{A}/rows", params={"s": "cue.ron", "v": synth.V25.hex(), "offset": 3, "limit": 10}).json()
        assert r["n"] == 2 and r["text"] == ["line 3", "line 4"] and r["v0"] == [60000, 80000]
        assert c.get(f"/api/entry/{A}/rows", params={"s": "nope"}).status_code == 404
        assert c.get(f"/api/entry/{A}/rows", params={"s": "cue.ron", "v": synth.V30.hex()}).status_code == 404

        row = c.get(f"/api/entry/{A}/row", params={"s": "video", "i": 2}).json()
        assert row["span"]["f0"] == 750 and row["span"]["v1"] == 45000 and len(row["vector"]["values"]) == 768 and row["section"]["role"] == "sequence"
        assert {("cue.ron", 2), ("frame", 4)} <= {(o["id"], o["i"]) for o in row["overlapping"]}
        assert c.get(f"/api/entry/{A}/row", params={"s": "video", "i": 7}).status_code == 404

        sim = c.get("/api/similar", params={"id": A, "s": "video", "i": 3, "ids": f"{A},{B}", "k": 2}).json()
        assert [e["entry"] for e in sim["entries"]] == [A, B] and sim["probe"]["space"] == synth.SPACE
        own = next(s for s in sim["entries"][0]["sections"] if s["id"] == "video")
        assert own["top"][0]["i"] == 3 and own["top"][0]["self"] and len(own["scores"]) == 7 and len(own["top"]) == 2
        assert sim["entries"][1]["sections"][0]["top"][0]["i"] == 3 and sim["entries"][1]["sections"][0]["top"][0]["span"]["f0"] == 1350
        near = c.get("/api/nearest", params={"id": A, "s": "video", "i": 3, "k": 4}).json()
        assert near["searched"] == 2 and (near["hits"][0]["entry"], near["hits"][0]["i"], near["hits"][0]["name"]) == (B, 3, "Synthetic") and len(near["hits"]) == 4
        near = c.get("/api/nearest", params={"id": A, "s": "video", "i": 3, "ids": A, "modality": "image"}).json()
        assert near["searched"] == 1 and {h["id"] for h in near["hits"]} == {"frame"}

        r = c.get("/api/matrix", params={"a": A, "asec": "video", "b": B, "bsec": "video"})
        assert r.status_code == 200 and r.headers["x-shape"] == "7x7" and r.headers["x-step"] == "1x1" and r.headers["x-rows"] == "7x7"
        m = np.frombuffer(r.content, "<f4").reshape(7, 7)
        lo, hi = map(float, r.headers["x-range"].split(","))
        assert m.argmax(axis=1).tolist() == list(range(7)) and abs(float(m.max()) - hi) < 1e-5 and lo < hi

        dd = c.get("/api/diff", params={"ids": f"{A},{B}"}).json()
        assert dd["same_title"] and dd["entries"] == [A, B] and dd["pairs"][0]["relation"] == "variant" and dd["pairs"][0]["matched"] == 7
        assert c.get("/api/diff", params={"ids": A}).status_code == 400

        # the query route: refused until the model is loaded; with a stub, one vector over every entry asked for
        assert c.post("/api/search", data={"q": "anything"}).status_code == 409
        calls = []

        def stub(text, image, audio):
            calls.append((text, bool(image), bool(audio)))
            return x["video"][5], {"kind": "stub", "embed_ms": 0.0}

        app.state.model.embed_query = stub
        res = c.post("/api/search", data={"q": "anything", "ids": f"{A},{B}", "k": 3, "dim": 256}).json()
        assert res["query"]["dim"] == 256 and calls == [("anything", False, False)] and [e["entry"] for e in res["entries"]] == [A, B]
        assert next(s for s in res["entries"][0]["sections"] if s["id"] == "video")["top"][0]["i"] == 5 and res["entries"][1]["sections"][0]["top"][0]["i"] == 5
        res = c.post("/api/search", data={"ids": A}, files={"image": ("x.png", b"\x89PNG", "image/png")})
        assert res.status_code == 200 and calls[-1] == (None, True, False)
        app.state.ws.close()
    print("workspace + rows: OK")


def test_import_routes():
    with tempfile.TemporaryDirectory() as d:
        lib, other = os.path.join(d, "lib"), os.path.join(d, "other")
        os.makedirs(lib); os.makedirs(other)
        pa, pb = os.path.join(lib, "a.ene"), os.path.join(other, "b.ene")
        x = synth.make_reference(pa)
        synth.make_rerender(pb, x)
        state = os.path.join(d, "home", "workspace.json")
        app = _app(d, state=state)
        c = TestClient(app)
        assert c.get("/api/workspace").json()["titles"] == 0

        # paths (what the command line, the native dialog and the path browser all end in)
        r = c.post("/api/workspace/add", json={"paths": [lib, os.path.join(d, "missing"), os.path.join(lib, "notes.txt")]}).json()
        assert r["tree"]["titles"] == 1 and len(r["refused"]) == 2
        r = c.post("/api/workspace/add", json={"paths": [pb, pb]}).json()                    # a single file, given twice
        assert r["tree"]["titles"] == 2 and r["refused"] == [] and len(r["tree"]["items"]) == 2
        g = next(g for g in r["tree"]["groups"] if g["path"] == other)
        assert not g["removable"] and g["files"] == [pb]
        assert json.load(open(state, encoding="utf-8"))["items"] == [{"path": lib, "kind": "dir"}, {"path": pb, "kind": "file"}]

        # the path browser: folders and .ene files only
        ls = c.get("/api/fs", params={"path": d}).json()
        assert {x_["name"] for x_ in ls["dirs"]} == {"home", "lib", "other"} and ls["files"] == [] and ls["parent"] == os.path.dirname(d)
        ls = c.get("/api/fs", params={"path": lib}).json()
        assert [f["name"] for f in ls["files"]] == ["a.ene"] and ls["files"][0]["bytes"] == os.path.getsize(pa)
        assert c.get("/api/fs").json()["dirs"] and c.get("/api/fs", params={"path": os.path.join(d, "missing")}).status_code == 404
        assert fs_list(lib, "media")["files"] == []

        # drag and drop: the bytes come through the browser, the file lands in the viewer's own folder
        data = open(pa, "rb").read()
        r = c.post("/api/upload", files=[("files", ("dropped.ene", io.BytesIO(data), "application/octet-stream")),
                                         ("files", ("junk.ene", io.BytesIO(b"junk" * 40), "application/octet-stream")),
                                         ("files", ("a.txt", io.BytesIO(data), "application/octet-stream"))]).json()
        assert len(r["added"]) == 1 and sorted(r["refused"]) == ["a.txt", "junk.ene"] and r["tree"]["titles"] == 3
        dropped = next(g for g in r["tree"]["groups"] if g["path"] == "dropped")
        assert dropped["entries"][0]["file"].endswith("-dropped.ene") and dropped["entries"][0]["versions"][0]["media"]["path"] is None

        # a remembered workspace comes back; removing an item forgets its titles
        app.state.ws.close()
        c2 = TestClient(_app(d, state=state))
        assert c2.get("/api/workspace").json()["titles"] == 3
        assert c2.post("/api/workspace/remove", json={"path": lib}).json()["titles"] == 2
        assert c2.post("/api/workspace/rescan").json()["titles"] == 2

        # anything that reads the disk or changes the workspace answers only to this computer
        far = TestClient(_app(d, lib), client=("192.168.1.50", 50000))
        assert far.get("/api/workspace").json()["titles"] == 1 and not far.get("/api/status").json()["local"]
        for method, url, kw in (("get", "/api/fs", {"params": {"path": d}}), ("post", "/api/workspace/add", {"json": {"paths": [other]}}),
                                ("post", "/api/workspace/remove", {"json": {"path": lib}}), ("post", "/api/workspace/rescan", {}),
                                ("post", "/api/dialog", {"json": {"kind": "folder"}}), ("post", "/api/upload", {"files": [("files", ("x.ene", io.BytesIO(data)))]}),
                                ("post", "/api/entry/x/media", {"json": {"version": "", "path": pa}})):
            assert getattr(far, method)(url, **kw).status_code == 403, url
        assert far.get("/api/workspace").json()["titles"] == 1
        assert c2.post("/api/dialog", json={"kind": "nope"}).status_code == 400
    print("import routes: OK")


def test_playability_and_locate():
    assert M.playability({"video": {"codec": "h264"}, "audio": [{"codec": "mp3"}, {"codec": "ac3"}]}, "x.mp4") == "direct"
    assert M.playability({"video": {"codec": "av1"}, "audio": [{"codec": "aac"}]}, "x.mkv") == "stream"            # Matroska is not on the documented lists
    assert M.playability({"video": {"codec": "av1"}, "audio": [{"codec": "ac3"}]}, "x.mp4") == "stream"
    assert M.playability({"video": {"codec": "hevc"}, "audio": []}, "x.mp4") == "stream" and M.playability({"video": {"codec": "vp9"}, "audio": []}, "x.webm") == "direct"
    assert M.playability({}, "x.mp4") == "stream" and M.frame_time(10, (25, 1)) == 0.38 and M.frame_time(0, (25, 1)) == 0.0 and abs(M.frame_time(2, (30000, 1001)) - 0.05005) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        lib, far = os.path.join(d, "lib"), os.path.join(d, "films")
        os.makedirs(lib); os.makedirs(far)
        pa = os.path.join(lib, "a.ene")
        synth.make_reference(pa, size=11)
        ws = Workspace()
        ws.add([lib])
        e = next(iter(ws.entries.values()))
        v = synth.V25.hex()
        assert e.media[v]["path"] is None and e.play_version() is None
        open(os.path.join(lib, "a.mkv"), "wb").write(b"x" * 5)                   # a video with the .ene's own name
        ws.scan()
        e = next(iter(ws.entries.values()))
        assert e.media[v]["note"] == "same name as the .ene" and e.media[v]["size_match"] is False and e.media[v]["mode"] == "stream"
        open(os.path.join(lib, "clip.mp4"), "wb").write(b"x" * 11)               # the file the description names wins
        ws.scan()
        e = next(iter(ws.entries.values()))
        assert e.media[v]["note"] == "next to the .ene" and e.media[v]["size_match"] is True and e.media[v]["mode"] == "direct" and e.play_version() == v
        os.remove(os.path.join(lib, "clip.mp4")); os.remove(os.path.join(lib, "a.mkv"))
        open(os.path.join(far, "clip.mp4"), "wb").write(b"x" * 11)               # the named file under another workspace folder
        ws.add([far])
        e = next(iter(ws.entries.values()))
        assert e.media[v]["note"] == "found under a workspace folder" and e.media[v]["path"] == os.path.join(far, "clip.mp4")
        other = os.path.join(d, "elsewhere.mp4")
        open(other, "wb").write(b"y" * 11)
        m = ws.set_media(e.id, v, other)                                          # by hand: wins over everything
        assert m["note"] == "located by hand" and m["path"] == other
        assert ws.verify_media(e.id, v)["hash_match"] is False                    # the record's source hash is 0x11 * 16
        assert ws.set_media(e.id, v, None)["note"] == "found under a workspace folder"
        try:
            ws.set_media(e.id, v, os.path.join(d, "missing.mp4")); raise AssertionError
        except FileNotFoundError:
            pass
        ws.close()
    print("playability + locate: OK")


def _grey(jpeg: bytes) -> float:
    from PIL import Image
    return float(np.asarray(Image.open(io.BytesIO(jpeg)).convert("L"), dtype=np.float64).mean())


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg is not on PATH")
def test_media_routes():
    with tempfile.TemporaryDirectory() as d:
        lib = os.path.join(d, "lib")
        os.makedirs(lib)
        clip = os.path.join(lib, "clip.mp4")
        # 4 s at 25 fps; frame N is a flat grey of luma 30 + 2 N, so a grabbed picture says which frame it is
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x180:r=25:d=4,format=yuv420p,geq=lum='30+2*N':cb=128:cr=128",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "50", "-bf", "2",
                        "-color_range", "tv", "-c:a", "aac", "-shortest", clip], check=True)
        pa = os.path.join(lib, "a.ene")
        synth.make_reference(pa, size=os.path.getsize(clip))
        app = _app(d, lib)
        c = TestClient(app)
        e = c.get("/api/workspace").json()["groups"][0]["entries"][0]
        A, v = e["id"], synth.V25.hex()
        m = e["versions"][0]["media"]
        assert m["path"] == clip and m["mode"] == "direct" and m["size_match"] and m["has_video"] and m["has_audio"] and e["play_version"] == v

        # the exact frame: every frame from a keyframe (0), across B-frames, to the last one
        grey = {}
        for f in (0, 1, 2, 3, 24, 25, 49, 50, 51, 73, 98, 99):
            r = c.get(f"/media/{A}/{v}/frame", params={"f": f, "w": 160})
            assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg", (f, r.text[:200])
            grey[f] = _grey(r.content)
        step = (grey[99] - grey[0]) / 99
        assert 1.8 < step < 2.6, grey                                                 # 2 luma codes per frame (2.33 in full-range grey)
        for f, g in grey.items():
            assert abs(g - (grey[0] + step * f)) < 0.45 * step, (f, g, grey)        # nearer to its own frame than to either neighbour
        r = c.get(f"/media/{A}/{v}/frame", params={"ms": 1010, "w": 160})             # a time: the frame shown at that moment (25)
        assert r.status_code == 200 and abs(_grey(r.content) - grey[25]) < 0.2 * step
        assert c.get(f"/media/{A}/{v}/frame", params={"f": 100000}).status_code == 404           # beyond the end
        assert c.get(f"/media/{A}/{synth.V30.hex()}/frame", params={"f": 1}).status_code == 404 and c.get(f"/media/nope/{v}/frame").status_code == 404

        r = c.get(f"/media/{A}/{v}/wave", params={"ms0": 500, "ms1": 2500, "w": 300, "h": 60})
        assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n"
        from PIL import Image
        img = Image.open(io.BytesIO(r.content))
        assert img.size == (300, 60) and np.asarray(img.convert("RGBA"))[..., 3].max() > 0

        r = c.get(f"/media/{A}/{v}/audio", params={"ms0": 1000, "ms1": 3000})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/mp4" and r.headers["accept-ranges"] == "bytes" and b"ftyp" in r.content[:16]
        r2 = c.get(f"/media/{A}/{v}/audio", params={"ms0": 1000, "ms1": 3000}, headers={"Range": "bytes=0-99"})
        assert r2.status_code == 206 and len(r2.content) == 100
        clip_a = os.path.join(d, "a.m4a")
        open(clip_a, "wb").write(r.content)
        pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", clip_a], capture_output=True, text=True, check=True).stdout)
        assert [s["codec_name"] for s in pr["streams"]] == ["aac"] and 1.9 < float(pr["format"]["duration"]) < 2.15

        r = c.get(f"/media/{A}/{v}/file", headers={"Range": "bytes=0-9"})
        assert r.status_code == 206 and r.headers["content-type"] == "video/mp4" and len(r.content) == 10

        # the transcoded stream: fragmented MP4 of exactly the span asked for, starting on the frame asked for
        r = c.get(f"/media/{A}/{v}/stream", params={"ms0": 1000, "ms1": 3000})
        assert r.status_code == 200 and r.headers["content-type"] == "video/mp4" and b"ftyp" in r.content[:16] and b"moof" in r.content
        out = os.path.join(d, "s.mp4")
        open(out, "wb").write(r.content)
        pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-count_frames", "-of", "json", out], capture_output=True, text=True, check=True).stdout)
        codecs = {s["codec_type"]: s for s in pr["streams"]}
        assert codecs["video"]["codec_name"] == "h264" and codecs["audio"]["codec_name"] == "aac" and codecs["video"]["pix_fmt"] == "yuv420p"
        assert int(codecs["video"]["nb_read_frames"]) == 50 and (codecs["video"]["width"], codecs["video"]["height"]) == (320, 180)
        first = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "2", "pipe:1"], capture_output=True).stdout
        assert abs(_grey(first) - (grey[0] + step * 25)) < 0.6 * step, (_grey(first), grey[25])       # the first picture is frame 25 (second 1.0)
        assert c.get(f"/media/{A}/{synth.V30.hex()}/stream").status_code == 404
        assert app.state.media.encoder()[1] in ("libx264", "h264_nvenc")

        # located by hand, and verified against the version's source hash (which this synthetic record does not match)
        r = c.post(f"/api/entry/{A}/media", json={"version": v, "path": os.path.join(d, "missing.mp4")})
        assert r.status_code == 404
        r = c.post(f"/api/entry/{A}/media/verify", json={"version": v}).json()
        assert r["hash_match"] is False and r["path"] == clip
        app.state.ws.close()
    print("media routes: OK")


if __name__ == "__main__":
    test_workspace_and_rows()
    test_import_routes()
    test_playability_and_locate()
    test_media_routes()
    print("ALL TESTS PASSED")
