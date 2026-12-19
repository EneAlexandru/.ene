"""What the viewer computes (eneview/explore.py) on synthetic files: units of time across two versions, the inspector,
overlapping rows, nearest rows, the similarity matrix, the cloud (projection and neighbours) and the structure comparison.

Run: uv run pytest eneview/tests/test_explore.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import ene  # noqa: E402
from ene.api import SectionSpec  # noqa: E402
from eneview import explore as X  # noqa: E402
from eneview.tests import synth  # noqa: E402


def test_rows_and_units():
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, "a.ene"), os.path.join(d, "b.ene")
        x = synth.make_reference(pa)
        synth.make_rerender(pb, x)
        with ene.open(pa) as fa, ene.open(pb) as fb:
            ta, tb = fa.title(), fb.title()
            st = X.title_static(ta)
            assert st["name"] == "Synthetic" and st["axis_fps"] == [25, 1] and st["duration_ms"] == 120000.0 and st["n_rows"] == 26
            assert [s["id"] for s in st["sections"]] == ["tag", "title", "cue.ron", "frame", "video"]             # the title part first
            v = st["versions"][0]
            assert v["reference"] and v["fps"] == [25, 1] and v["duration_ms"] == 120000.0 and v["source"]["filename"] == "clip.mp4" and v["source_hash"] == "11" * 16
            sec = next(s for s in st["sections"] if s["id"] == "video")
            assert sec["prep_object"] == synth.P_VIDEO and len(sec["prep"]) == 16 and sec["bytes"] > 0 and sec["part"] == "timeline"

            # the reference: version frames = axis frames; both clocks agree
            r = X.rows(ta.section("video"))
            assert r["n"] == 7 and r["f0"].tolist()[:3] == [0, 300, 750] and r["a0"].tolist() == r["f0"].tolist() and r["v1"].tolist()[0] == 12000 == r["t1"].tolist()[0]
            assert X.rows(ta.section("cue.ron"), 1, 2)["text"] == ["line 1", "line 2"] and X.rows(ta.section("cue.ron"), 1, 2)["v0"].tolist() == [20000, 40000]
            r = X.rows(ta.section("tag"))
            assert r["text"] == ["a", "b", "c"] and "f0" not in r and not r["timeline"]

            # the 30 fps version: other frames, the same axis spans and the same times on both clocks (a real-time re-render)
            rb = X.rows(tb.section("video"))
            assert rb["f0"].tolist()[:3] == [0, 360, 900] and rb["f1"].tolist()[0] == 360
            assert rb["a0"].tolist() == [0, 300, 750, 1125, 1775, 1900, 2325] and rb["a1"].tolist()[0] == 300
            assert rb["v0"].tolist() == rb["t0"].tolist() == [0, 12000, 30000, 45000, 71000, 76000, 93000]
            assert X.title_static(tb)["duration_ms"] == 120000.0 and X.title_static(tb)["versions"][0]["map_a"] == 25 / 30

            ln = X.lanes(ta)
            assert [x_["id"] for x_ in ln] == ["cue.ron", "frame", "video"] and ln[1]["t0"].tolist()[1] == 10400 and ln[1]["t1"].tolist()[1] == 10440
    print("rows + units: OK")


def test_inspector_and_overlap():
    with tempfile.TemporaryDirectory() as d:
        pa = os.path.join(d, "a.ene")
        x = synth.make_reference(pa)
        with ene.open(pa) as f:
            t = f.title()
            s = t.section("video")
            det = X.row_detail(t, s, 2)
            sp, vec = det["span"], det["vector"]
            assert (sp["f0"], sp["f1"], sp["frames"], sp["v0"], sp["v1"]) == (750, 1125, 375, 30000.0, 45000.0) and sp["map_a"] == 1.0
            assert vec["dim"] == 768 and abs(vec["norm"] - 1) < 2e-2 and len(vec["values"]) == 768 and vec["scale"] is None       # 7 rows: fp16 under `compact`
            assert [p["dim"] for p in vec["prefix"]] == [768, 512, 256, 128] and abs(vec["prefix"][0]["norm"] - 1) < 1e-6 and 0.2 < vec["prefix"][3]["norm"] < 0.7
            assert abs(vec["cos_prev"] - float(x["video"][2] @ x["video"][1])) < 2e-3 and X.row_detail(t, s, 0)["vector"]["cos_prev"] is None
            assert det["text"] is None and X.row_detail(t, t.section("cue.ron"), 3)["text"] == "line 3"
            assert X.row_detail(t, t.section("tag"), 1)["span"] is None
            try:
                X.row_detail(t, s, 7); raise AssertionError
            except IndexError:
                pass
            # sequence 2 = [750, 1125) frames = [30 s, 45 s): cue 2 (40 s) and frames 3 and 4 (760, 1010) fall inside, frame 5 (1260) does not
            ov = X.overlapping(t, s, 2)
            got = {(o["id"], o["i"]) for o in ov}
            assert ("cue.ron", 2) in got and {("frame", 3), ("frame", 4)} <= got and ("frame", 5) not in got and all(o["id"] != "video" for o in ov)
            o = next(o for o in ov if (o["id"], o["i"]) == ("cue.ron", 2))
            assert o["overlap"] == 75 and o["text"] == "line 2" and abs(o["score"] - float(x["video"][2] @ x["cue.ron"][2])) < 2e-3
            assert X.overlapping(t, t.section("tag"), 0) == []
    print("inspector + overlap: OK")


def test_scores_nearest_matrix():
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, "a.ene"), os.path.join(d, "b.ene")
        x = synth.make_reference(pa)
        synth.make_rerender(pb, x)
        with ene.open(pa) as fa, ene.open(pb) as fb:
            ta, tb = fa.title(), fb.title()
            sa = ta.section("video")
            q = sa.vectors[3]
            res = X.score_title(ta, q, synth.SPACE, k=3, probe=(X.key_of(sa), 3))
            own = next(r for r in res if r["id"] == "video")
            assert own["top"][0]["i"] == 3 and own["top"][0]["self"] and own["top"][0]["score"] > 0.999 and own["top"][0]["z"] > 2 and len(own["scores"]) == 7
            assert own["top"][0]["span"]["t0"] == 45000.0 and len(res) == 5 and [h["score"] for h in own["top"]] == sorted((h["score"] for h in own["top"]), reverse=True)
            assert X.score_title(ta, q, "another-space") == []
            other = X.score_title(tb, q, synth.SPACE, k=2, dim=256)                    # the same moment in the re-render, at a narrower width
            assert other[0]["top"][0]["i"] == 3 and other[0]["top"][0]["score"] > 0.9 and other[0]["top"][0]["span"]["f0"] == 1350
            near = X.top_rows([("a", ta), ("b", tb)], q, synth.SPACE, k=3, probe=("a", X.key_of(sa), 3))
            assert (near[0]["entry"], near[0]["id"], near[0]["i"]) == ("b", "video", 3) and all((h["entry"], h["id"], h["i"]) != ("a", "video", 3) for h in near)
            assert X.top_rows([("a", ta)], q, synth.SPACE, k=5, modality="text")[0]["modality"] == "text"

            m, step_a, step_b = X.similarity_matrix(sa, tb.section("video"))
            assert m.shape == (7, 7) and (step_a, step_b) == (1, 1) and m.argmax(axis=1).tolist() == list(range(7)) and m.diagonal().min() > 0.9
            m, step_a, step_b = X.similarity_matrix(ta.section("frame"), sa, max_side=4)              # 10 x 7 pooled to 4 x 4
            assert m.shape == (4, 4) and (step_a, step_b) == (3, 2) and np.isfinite(m).all()
    print("scores + nearest + matrix: OK")


def test_cloud():
    with tempfile.TemporaryDirectory() as d:
        pa = os.path.join(d, "a.ene")
        x = synth.make_reference(pa)
        with ene.open(pa) as f:
            t = f.title()
            ln = {l["id"]: l for l in X.lanes(t)}
            assert ln["frame"]["instant"] and not ln["video"]["instant"] and ln["frame"]["f0"].tolist()[:2] == [10, 260]      # single frames; the picture of a row

            c = X.cloud(t, k=4)
            assert (c["n"], c["dim"], c["k"], c["space"]) == (26, 768, 4, synth.SPACE) and c["modalities"] == ["video", "image", "text", "mixed"]
            assert [(s["id"], s["offset"], s["count"]) for s in c["sections"]] == [("video", 0, 7), ("frame", 7, 10), ("tag", 17, 3), ("cue.ron", 20, 5), ("title", 25, 1)]
            assert c["sections"][0]["labels"] is None and c["sections"][2]["labels"] == ["a", "b", "c"] and c["sections"][4]["labels"] == ["Synthetic"]

            # the picture: three principal axes, scaled into [-1, 1], each keeping less of the spread than the one before
            assert c["xyz"].shape == (26, 3) and abs(float(np.abs(c["xyz"]).max()) - 1.0) < 1e-6
            v = c["variance"]
            assert v[0] >= v[1] >= v[2] > 0 and sum(v) < 1
            full = np.concatenate([t.section(i).vectors for i in ("video", "frame", "tag", "cue.ron", "title")]).astype(np.float32)   # the rows as the file stores them
            full /= np.linalg.norm(full, axis=1, keepdims=True)
            assert np.allclose(full, np.concatenate([x["video"], x["frame"], x["tag"], x["cue.ron"], x["title"]]), atol=1e-3)
            cen = full - full.mean(axis=0)
            sv = np.linalg.svd(cen, compute_uv=False) ** 2
            assert np.allclose(v, (sv / sv.sum())[:3], atol=1e-5)                                  # the shares PCA gives
            assert np.allclose(np.abs(np.corrcoef(c["xyz"][:, 0], cen @ np.linalg.svd(cen, full_matrices=False)[2][0])[0, 1]), 1.0, atol=1e-5)

            # the neighbours: found in the whole space, per modality, never the row itself, best first
            nn, ns = c["nn"], c["ns"]
            assert nn.shape == (26, 4, 4) and ns.shape == (26, 4, 4)
            sim = full @ full.T
            np.fill_diagonal(sim, -np.inf)
            mod = np.array([0] * 7 + [1] * 10 + [2] * 8 + [3])
            for i in range(26):
                for m in range(4):
                    cols = np.nonzero(mod == m)[0]
                    cols = cols[cols != i]
                    want = cols[np.argsort(-sim[i, cols], kind="stable")][:4]
                    got = nn[i, m][nn[i, m] >= 0]
                    assert got.tolist() == want.tolist(), (i, m)
                    assert np.allclose(ns[i, m, :len(got)], sim[i, want], atol=1e-5) and (nn[i, m, len(got):] == -1).all()
            assert (nn[25, 3] == -1).all() and nn[0, 3].tolist() == [25, -1, -1, -1]                # one mixed row: nobody's neighbour but itself
            sec = t.section("video")
            near = X.top_rows([("a", t)], sec.vectors[3], synth.SPACE, k=1, probe=("a", X.key_of(sec), 3))[0]
            best = max(((int(nn[3, m, 0]), float(ns[3, m, 0])) for m in range(4)), key=lambda p: p[1])
            where = next(s for s in c["sections"] if s["offset"] <= best[0] < s["offset"] + s["count"])
            assert (where["id"], best[0] - where["offset"]) == (near["id"], near["i"]) and abs(best[1] - near["score"]) < 1e-3   # the inspector's nearest row

            assert X.cloud(t, k=1000)["k"] == 25                                                  # never more neighbours than other rows
            none = X.cloud(t, space="another-space")
            assert none["n"] == 0 and none["sections"] == [] and none["spaces"] == {synth.SPACE: 26}

            # one answer: a header and three arrays
            b = X.cloud_bytes(c)
            hl = int.from_bytes(b[:4], "little")
            import json
            head = json.loads(b[4:4 + hl])
            assert hl % 4 == 0 and head["n"] == 26 and "xyz" not in head and head["sections"][3]["labels"][0] == "line 0"
            off = 4 + hl
            assert np.array_equal(np.frombuffer(b, "<f4", 26 * 3, off).reshape(26, 3), c["xyz"])
            assert np.array_equal(np.frombuffer(b, "<i4", 26 * 16, off + 26 * 12).reshape(26, 4, 4), nn)
            assert np.array_equal(np.frombuffer(b, "<f4", 26 * 16, off + 26 * 12 + 26 * 64).reshape(26, 4, 4), ns) and len(b) == off + 26 * 12 + 2 * 26 * 64
    print("cloud: OK")


def test_structure():
    with tempfile.TemporaryDirectory() as d:
        pa, pb, pc, pf, po = (os.path.join(d, n) for n in ("a.ene", "b.ene", "copy.ene", "fast.ene", "more.ene"))
        x = synth.make_reference(pa)
        synth.make_rerender(pb, x)
        shutil.copy(pa, pc)
        ene.rewrite(pa, pf, policy="fast")
        shutil.copy(pa, po)
        with ene.open(po) as f:                                            # one more packet: a synopsis in the title part
            f.add_section(SectionSpec("synopsis", synth.V25, space=synth.SPACE, modality="text", role="synopsis", lang="eng",
                                      vectors=synth.unit(np.random.default_rng(3), 1), texts=["A test."], prep=synth.P_TEXT))
            f.save()
        with ene.open(pa) as fa, ene.open(pb) as fb, ene.open(pc) as fc, ene.open(pf) as ff, ene.open(po) as fo:
            ta = fa.title()
            # a byte copy: every section a duplicate by the format's rule, row for row
            dd = X.structure_diff([("a", ta), ("copy", fc.title())])
            assert dd["same_title"] and len(dd["pairs"]) == 5 and all(p["relation"] == "duplicate" and p["only_a"] == p["only_b"] == 0 for p in dd["pairs"])
            assert all(p["cos_min"] > 0.9999 for p in dd["pairs"]) and {p["match"] for p in dd["pairs"]} == {"segment", "text"}
            assert all(s["everywhere"] and s["same_key"] and s["same_prep"] and s["same_count"] for s in dd["sections"]) and dd["versions"][0]["same"]

            # rewritten under `fast` (fp32 below 1 024 rows): the same rows under another key
            dd = X.structure_diff([("a", ta), ("fast", ff.title())])
            assert all(p["relation"] == "same-source" and p["same_prep"] and not p["same_key"] and p["matched"] > 0 for p in dd["pairs"])
            assert min(p["cos_min"] for p in dd["pairs"]) > 0.999 and not any(s["same_key"] for s in dd["sections"])

            # one more packet: a section only the second file has; everything else still duplicates
            dd = X.structure_diff([("a", ta), ("more", fo.title())])
            syn = next(s for s in dd["sections"] if s["id"] == "synopsis")
            assert not syn["everywhere"] and syn["per"][0] == [] and syn["per"][1][0]["count"] == 1 and syn["lang"] == "eng"
            assert len(dd["pairs"]) == 5 and all(p["relation"] == "duplicate" for p in dd["pairs"]) and dd["titles"][1]["sections"] == 6

            # another version of the same title: rows paired on the axis, a variant (another version, another fingerprint)
            dd = X.structure_diff([("a", ta), ("b", fb.title())])
            assert dd["same_title"] and [v["everywhere"] for v in dd["versions"]] == [False, False]
            p = next(p for p in dd["pairs"] if p["id"] == "video")
            assert p["relation"] == "variant" and p["match"] == "segment" and p["matched"] == 7 and not p["same_version"] and not p["same_prep"] and p["cos_median"] > 0.9
            assert len(dd["pairs"]) == 1 and next(s for s in dd["sections"] if s["id"] == "frame")["per"][1] == []
    print("structure: OK")


if __name__ == "__main__":
    test_rows_and_units()
    test_inspector_and_overlap()
    test_scores_nearest_matrix()
    test_structure()
    print("ALL TESTS PASSED")
