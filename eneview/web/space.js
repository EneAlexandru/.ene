/* eneview - the cloud: every row of a title that lives in one vector space, as a point in 3D.
   The picture is a projection (the three principal axes of the rows; the share of the spread they keep is written under
   it); the neighbours are not read off the picture but found in the whole space by the server, so a line may join two
   points that look far apart. A point wears the colour and the shape of its modality.
   The row in focus is the selected row or, while something plays, the row of the followed section under the needle; its
   nearest rows are joined to it and named (the row's text when the file stores one, else section, row and time). The rows of
   the other sections at the same moment are ringed. Drag = turn, Ctrl + wheel = zoom, click = select, double click = play. */
import { $, axisToVersionMs, clip, cssVar, esc, fmtT, frameUrl, markPath, modColor, MOD } from './util.js';
import { version } from './store.js';
import { cellEnds, rowAt } from './timeline.js';

const cam = { yaw: 0.55, pitch: 0.32, zoom: 1.25 };                     // kept between views: opening a section does not turn the cloud back
const opt = { nbMod: '', nbK: 0, labels: 'near', follow: '', trail: true, spin: false };
const TRAIL = 6;               // rows of the followed section drawn behind the one in focus: a choice of the drawing
const PLAIN_ABOVE = 6000;      // more points than this are drawn as plain squares: bounds the drawing time, not the content
const LABEL_CHARS = 42;        // a label is cut here; the whole text is in the tip and in the inspector

export function parseCloud(buf) {
  const hl = new DataView(buf).getUint32(0, true), c = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const n = c.n, M = c.modalities.length, k = c.k;
  let off = 4 + hl;
  c.xyz = new Float32Array(buf, off, n * 3); off += n * 12;
  c.nn = new Int32Array(buf, off, n * M * k); off += n * M * k * 4;
  c.ns = new Float32Array(buf, off, n * M * k);
  c.sec = new Uint16Array(n); c.mod = new Uint8Array(n);
  c.sections.forEach((s, si) => { s.m = c.modalities.indexOf(s.modality); for (let i = 0; i < s.count; i++) { c.sec[s.offset + i] = si; c.mod[s.offset + i] = s.m; } });
  c.byKey = Object.fromEntries(c.sections.map(s => [s.key, s]));
  return c;
}

export class SpaceView {
  /* e: entry summary; cloud: parseCloud(); lanes: /lanes (spans on the axis, for the rows under the needle) */
  constructor(host, { e, cloud, lanes, onPick = null, onPlay = null, onFocus = null }) {
    Object.assign(this, { host, e, c: cloud, onPick, onPlay, onFocus });
    const c = cloud, n = c.n;
    this.hidden = new Set(); this.sel = -1; this.live = false; this.nowAt = -1; this.now = []; this.hover = -1; this.ms = null; this._nb = null; this._nbOf = -2;
    this.px = new Float32Array(n); this.py = new Float32Array(n); this.pz = new Float32Array(n); this.ps = new Float32Array(n); this.order = Uint32Array.from({ length: n }, (_, i) => i);
    this.tl = [];                                                         // timeline sections of the cloud, with their lanes
    for (const s of c.sections) { const l = lanes.lanes.find(x => x.key === s.key); if (l) { s.lane = { ...l, end: cellEnds(l, lanes.duration_ms || 1) }; this.tl.push(s); } }
    if (!opt.nbK || opt.nbK > c.k) opt.nbK = c.k;
    if (opt.nbMod && !c.modalities.includes(opt.nbMod)) opt.nbMod = '';
    if (opt.follow && !this.tl.some(s => s.key === opt.follow)) opt.follow = '';
    const pct = v => (v * 100).toFixed(1) + ' %', kept = c.variance.reduce((a, b) => a + b, 0), ks = [...new Set([3, 5, 8, 12, 16, c.k].filter(k => k <= c.k))].sort((a, b) => a - b);
    host.innerHTML = `<div class="space"><div class="space-tools">
        <label title="the rows joined to the row in focus: its nearest by cosine in all ${c.dim} dimensions">nearest <select data-o="nbK">${ks.map(k => `<option>${k}</option>`).join('')}</select>
          <select data-o="nbMod"><option value="">of any modality</option>${c.modalities.map(m => `<option value="${m}">${m} rows</option>`).join('')}</select></label>
        <label title="which points are named">names <select data-o="labels"><option value="near">focus and nearest</option><option value="text">+ every row with text</option><option value="none">none</option></select></label>
        ${this.tl.length ? `<label title="while something plays, the row in focus is the row of this section under the needle">follow <select data-o="follow"><option value="">the selected section</option>${this.tl.map(s => `<option value="${esc(s.key)}">${esc(s.id)}</option>`).join('')}</select></label>
        <label class="toggle" title="the last ${TRAIL} rows of the followed section before the one in focus, joined in order"><input type="checkbox" data-o="trail">trail</label>` : ''}
        <label class="toggle" title="turn slowly"><input type="checkbox" data-o="spin">spin</label>
        <span class="spacer" style="flex:1"></span><button class="btn ghost small" data-z="0.8" title="zoom in (Ctrl + wheel)">+</button><button class="btn ghost small" data-z="1.25" title="zoom out">−</button><button class="btn ghost small" data-z="reset" title="the first view">reset</button></div>
      <div class="space-stage"><canvas></canvas><div class="tip"></div></div>
      <div class="small muted space-note" title="Drag to turn · Ctrl + wheel to zoom · click a point to select its row · double click to play it">${n.toLocaleString('en-US')} rows of <code>${esc(c.space)}</code> · the picture keeps <b>${pct(kept)}</b> of their spread; the nearest rows are found in all ${c.dim} dimensions, so a line may join points that look far apart.</div></div>`;
    this.canvas = $('canvas', host); this.tip = $('.tip', host);
    for (const el of host.querySelectorAll('[data-o]')) {
      const k = el.dataset.o;
      if (el.type === 'checkbox') { el.checked = opt[k]; el.onchange = () => { opt[k] = el.checked; if (k === 'spin') this._spin(); this.req(); }; }
      else { el.value = String(opt[k]); el.onchange = () => { opt[k] = k === 'nbK' ? +el.value : el.value; this._nbOf = -2; if (k === 'follow') this._now(); this._changed(); }; }
    }
    for (const b of host.querySelectorAll('[data-z]')) b.onclick = () => { if (b.dataset.z === 'reset') Object.assign(cam, { yaw: 0.55, pitch: 0.32, zoom: 1.25 }); else cam.zoom = Math.max(0.3, Math.min(cam.zoom / +b.dataset.z, 12)); this.req(); };
    const cv = this.canvas;
    cv.addEventListener('pointerdown', ev => { this._drag = { x: ev.clientX, y: ev.clientY, yaw: cam.yaw, pitch: cam.pitch, moved: false }; cv.setPointerCapture(ev.pointerId); });
    cv.addEventListener('pointermove', ev => {
      const d = this._drag;
      if (d) {
        if (Math.abs(ev.clientX - d.x) + Math.abs(ev.clientY - d.y) > 4) { d.moved = true; cv.classList.add('drag'); this.tip.style.display = 'none'; }
        if (d.moved) { cam.yaw = d.yaw + (ev.clientX - d.x) * 0.008; cam.pitch = Math.max(-1.5, Math.min(1.5, d.pitch + (ev.clientY - d.y) * 0.008)); this.req(); }
        return;
      }
      this._hover(ev);
    });
    cv.addEventListener('pointerup', ev => {
      const d = this._drag; this._drag = null; cv.classList.remove('drag');
      if (d && !d.moved) { const i = this._pick(ev); if (i >= 0 && this.onPick) { const s = c.sections[c.sec[i]]; this.onPick(s.key, i - s.offset); } }
    });
    cv.addEventListener('dblclick', ev => { const i = this._pick(ev); if (i >= 0 && this.onPlay) { const s = c.sections[c.sec[i]]; this.onPlay(s.key, i - s.offset); } });
    cv.addEventListener('pointerleave', () => { this.tip.style.display = 'none'; clearTimeout(this._tipT); if (this.hover >= 0) { this.hover = -1; this.req(); } });
    cv.addEventListener('wheel', ev => { if (!ev.ctrlKey) return; ev.preventDefault(); cam.zoom = Math.max(0.3, Math.min(cam.zoom * (ev.deltaY < 0 ? 1.15 : 1 / 1.15), 12)); this.req(); }, { passive: false });
    this._ro = new ResizeObserver(() => this.req()); this._ro.observe(host);
    this._spin(); this.req();
  }

  destroy() { this.dead = true; this._ro.disconnect(); cancelAnimationFrame(this._raf); cancelAnimationFrame(this._spinRaf); clearTimeout(this._tipT); this.host.innerHTML = ''; }
  req() { if (this.dead || this._raf) return; this._raf = requestAnimationFrame(() => { this._raf = 0; this.draw(); }); }
  _spin() { cancelAnimationFrame(this._spinRaf); const step = () => { if (this.dead || !opt.spin) return; if (!this._drag) { cam.yaw += 0.004; this.req(); } this._spinRaf = requestAnimationFrame(step); }; if (opt.spin) this._spinRaf = requestAnimationFrame(step); }

  /* ---- what is in focus */
  setHidden(set) { this.hidden = new Set(set); this._nbOf = -2; this._changed(); }
  /* the selected row (key of its section, row), or none */
  setSelection(key, row) { const s = key && this.c.byKey[key]; this.sel = s && row != null && row < s.count ? s.offset + row : -1; this.selKey = key || null; this.live = false; this._now(); this._changed(); }
  /* the needle, in ms on the axis; `playing`: something is being played, so the focus follows it */
  setNow(ms, playing) { this.ms = ms; this.live = !!playing; const was = this.now.join(), wasAt = this.nowAt; this._now(); if (was !== this.now.join() || wasAt !== this.nowAt || playing !== this._wasLive) { this._wasLive = playing; this._changed(); } }
  _followed() { return this.tl.find(s => s.key === opt.follow) || this.tl.find(s => s.key === this.selKey) || this.tl.find(s => s.modality === 'video' && s.count > 1) || this.tl[0]; }
  _now() {
    this.now = []; this.nowAt = -1;
    if (this.ms == null) return;
    const f = this._followed();
    // half a millisecond forward: the lanes' times are rounded to the millisecond, the needle is not
    for (const s of this.tl) { const i = rowAt(s.lane, this.ms + 0.5); if (i >= 0) { this.now.push(s.offset + i); if (s === f) this.nowAt = s.offset + i; } }
  }
  get focus() { return this.live && this.nowAt >= 0 ? this.nowAt : this.sel >= 0 ? this.sel : this.nowAt; }
  /* the nearest rows of the row in focus: [{i, score}], best first */
  neighbours() {
    const f = this.focus;
    if (f === this._nbOf) return this._nb;
    const c = this.c, M = c.modalities.length, k = c.k, out = [];
    if (f >= 0) for (let m = 0; m < M; m++) {
      if (opt.nbMod ? c.modalities[m] !== opt.nbMod : this.hidden.has(c.modalities[m])) continue;
      for (let j = 0; j < k; j++) { const i = c.nn[(f * M + m) * k + j]; if (i >= 0) out.push({ i, score: c.ns[(f * M + m) * k + j] }); }
    }
    out.sort((a, b) => b.score - a.score);
    this._nbOf = f; this._nb = out.slice(0, opt.nbK);
    return this._nb;
  }
  _where(i) { const s = this.c.sections[this.c.sec[i]]; return { key: s.key, i: i - s.offset }; }
  _changed() { this.req(); if (this.onFocus) { const f = this.focus; this.onFocus(f >= 0 ? this._where(f) : null, this.neighbours().map(h => ({ ...this._where(h.i), score: h.score }))); } }

  /* ---- names */
  name(i, long = false) {
    const s = this.c.sections[this.c.sec[i]], r = i - s.offset, t = s.labels && s.labels[r];
    if (t) return long ? t : clip(t, LABEL_CHARS);
    return `${s.id}${s.count > 1 ? ' #' + r : ''}${s.lane ? ' · ' + fmtT(s.lane.t0[r]) : ''}`;
  }

  /* ---- pointer */
  _pick(ev) {
    const r = this.canvas.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top, c = this.c;
    let best = -1, bd = 0;                                                // within 10 px; of two about as near, the one in front
    for (let i = 0; i < c.n; i++) {
      if (this.hidden.has(c.modalities[c.mod[i]])) continue;
      const dx = this.px[i] - x, dy = this.py[i] - y, d = dx * dx + dy * dy;
      if (d > 100) continue;
      if (best < 0 || d < bd - 9 || (Math.abs(d - bd) <= 9 && this.pz[i] > this.pz[best])) { best = i; bd = d; }
    }
    return best;
  }
  _hover(ev) {
    const i = this._pick(ev);
    this.canvas.classList.toggle('over', i >= 0);
    if (i < 0) { this.tip.style.display = 'none'; clearTimeout(this._tipT); if (this.hover >= 0) { this.hover = -1; this.req(); } return; }
    if (i !== this.hover) {
      this.hover = i; this.req();
      const c = this.c, s = c.sections[c.sec[i]], r = i - s.offset, f = this.focus, ver = version(this.e, s.version), m = ver && ver.media;
      let cos = '';
      if (f >= 0 && f !== i) {
        const M = c.modalities.length, base = (f * M + s.m) * c.k; let hit = null;
        for (let j = 0; j < c.k; j++) if (c.nn[base + j] === i) hit = { j, v: c.ns[base + j] };
        cos = hit ? `<div>cosine with the row in focus <b>${hit.v.toFixed(3)}</b> · its ${hit.j + 1}${['st', 'nd', 'rd'][hit.j] || 'th'} nearest ${s.modality} row</div>` : `<div class="muted">not among the ${c.k} ${s.modality} rows nearest to the row in focus</div>`;
      }
      const text = s.labels && s.labels[r];
      this.tip.innerHTML = `<b>${MOD[s.modality] || ''} ${esc(s.id)}</b> #${r}${s.lane ? ' · ' + fmtT(s.lane.t0[r], true) + (s.lane.t1[r] - s.lane.t0[r] > 100 ? ' – ' + fmtT(s.lane.t1[r], true) : '') : ` <span class="muted">${s.part} part</span>`}` +
        (text ? `<div>${esc(clip(text, 240))}</div>` : '') + cos + (s.lane && s.lane.f0 && m && m.path && m.has_video ? `<img data-src="${frameUrl(this.e.id, ver.id, s.lane.f0[r], 240)}" alt="">` : '');
      this.tip.style.display = 'block';
      clearTimeout(this._tipT);
      this._tipT = setTimeout(() => { for (const im of this.tip.querySelectorAll('img[data-src]')) { im.src = im.dataset.src; im.removeAttribute('data-src'); } }, 160);
    }
    const b = this.canvas.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top;
    this.tip.style.left = Math.max(0, Math.min(x + 14, b.width - 330)) + 'px'; this.tip.style.top = Math.min(y + 18, Math.max(0, b.height - 60)) + 'px';
  }

  /* ---- the picture */
  draw() {
    const cv = this.canvas; if (this.dead || !cv.isConnected || !cv.offsetParent) return;
    const W = cv.clientWidth, H = cv.clientHeight, dpr = devicePixelRatio || 1; if (!W || !H) return;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const c = this.c, n = c.n, col = { surface: cssVar('--surface'), grid: cssVar('--grid'), axis: cssVar('--axis'), muted: cssVar('--muted'), ink: cssVar('--ink'), ink2: cssVar('--ink-2') };
    const font = cssVar('--font'), mcol = c.modalities.map(modColor), hid = c.modalities.map(m => this.hidden.has(m));
    g.fillStyle = col.surface; g.fillRect(0, 0, W, H);
    if (!n) { g.fillStyle = col.muted; g.font = '13px ' + font; g.textAlign = 'center'; g.fillText('No rows to show in this space.', W / 2, H / 2); return; }

    // turn about the vertical axis, tilt, then a mild perspective
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch), R = Math.min(W, H) * 0.4 * cam.zoom, D = 3.4, cx = W / 2, cyy = H / 2;
    const proj = (x, y, z) => { const x1 = x * cy + z * sy, z1 = -x * sy + z * cy, y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp, s = D / (D - z2); return [cx + x1 * R * s, cyy - y1 * R * s, z2, s]; };
    for (let i = 0; i < n; i++) { const p = proj(c.xyz[i * 3], c.xyz[i * 3 + 1], c.xyz[i * 3 + 2]); this.px[i] = p[0]; this.py[i] = p[1]; this.pz[i] = p[2]; this.ps[i] = p[3]; }
    this.order.sort((a, b) => this.pz[a] - this.pz[b]);                    // far points first

    // the three axes of the projection, through the centre of the rows
    const placed = [];                                                     // boxes of what is already written: a name never covers another
    g.lineWidth = 1; g.font = '11px ' + font; g.textBaseline = 'middle';
    for (let a = 0; a < 3; a++) {
      const v = [0, 0, 0]; v[a] = 1.08; const p = proj(v[0], v[1], v[2]), q = proj(-v[0], -v[1], -v[2]), t = `axis ${a + 1} · ${(c.variance[a] * 100).toFixed(1)} %`, right = p[0] >= cx, tw = g.measureText(t).width;
      g.strokeStyle = col.grid; g.beginPath(); g.moveTo(q[0], q[1]); g.lineTo(p[0], p[1]); g.stroke();
      g.fillStyle = col.muted; g.textAlign = right ? 'left' : 'right'; g.fillText(t, p[0] + (right ? 5 : -5), p[1]);
      placed.push(right ? [p[0] + 3, p[1] - 8, p[0] + 7 + tw, p[1] + 8] : [p[0] - 7 - tw, p[1] - 8, p[0] - 3, p[1] + 8]);
    }

    const f = this.focus, nb = f >= 0 ? this.neighbours().filter(h => !hid[c.mod[h.i]]) : [], lit = new Map();     // point -> radius
    for (const i of this.now) if (!hid[c.mod[i]]) lit.set(i, 5);
    for (const h of nb) lit.set(h.i, 5);
    if (f >= 0) lit.set(f, 7);
    if (this.hover >= 0 && !lit.has(this.hover)) lit.set(this.hover, 5);

    // every row: its modality's colour and shape, nearer points stronger; with a row in focus the rest steps back
    const plain = n > PLAIN_ABOVE, base = f >= 0 ? 0.3 : 0.5, r0 = plain ? 1.3 : 2.6;
    for (let o = 0; o < n; o++) {
      const i = this.order[o], m = c.mod[i]; if (hid[m] || lit.has(i)) continue;
      const s = this.ps[i], r = r0 * s * Math.sqrt(cam.zoom);
      g.globalAlpha = base + 0.4 * Math.max(0, Math.min(1, (this.pz[i] + 1) / 2));
      g.fillStyle = g.strokeStyle = mcol[m];
      if (plain) g.fillRect(this.px[i] - r, this.py[i] - r, 2 * r, 2 * r);
      else { markPath(g, c.modalities[m], this.px[i], this.py[i], r); if (c.modalities[m] === 'mixed') { g.lineWidth = 1.5; g.stroke(); } else g.fill(); }
    }
    g.globalAlpha = 1;

    // where the followed section has just been
    if (opt.trail && f >= 0) {
      const s = c.sections[c.sec[f]];
      if (s.lane) for (let j = Math.max(s.offset, f - TRAIL); j < f; j++) {
        g.globalAlpha = 0.25 + 0.6 * (1 - (f - j - 1) / TRAIL); g.strokeStyle = mcol[s.m]; g.lineWidth = 1.5; g.setLineDash([4, 3]);
        g.beginPath(); g.moveTo(this.px[j], this.py[j]); g.lineTo(this.px[j + 1], this.py[j + 1]); g.stroke();
      }
      g.globalAlpha = 1; g.setLineDash([]);
    }
    // the nearest rows, joined to the row in focus: the nearer in rank, the stronger the line
    nb.forEach((h, k) => { g.globalAlpha = 0.85 - 0.55 * k / Math.max(nb.length - 1, 1); g.strokeStyle = col.ink; g.lineWidth = 1.25; g.beginPath(); g.moveTo(this.px[f], this.py[f]); g.lineTo(this.px[h.i], this.py[h.i]); g.stroke(); });
    g.globalAlpha = 1;

    const dot = (i, r, ring) => {                                          // a point that stands out: a ring of the surface around its shape
      const mod = c.modalities[c.mod[i]], x = this.px[i], y = this.py[i];
      markPath(g, mod, x, y, r + 2); g.fillStyle = col.surface; g.fill();
      markPath(g, mod, x, y, r); g.fillStyle = g.strokeStyle = mcol[c.mod[i]];
      if (mod === 'mixed') { g.lineWidth = 2.5; g.stroke(); } else g.fill();
      if (ring) { g.beginPath(); g.arc(x, y, r + 4.5, 0, 6.2832); g.strokeStyle = col.ink; g.lineWidth = ring; g.stroke(); }
    };
    const nowSet = new Set(this.now);
    for (const [i, r] of [...lit].sort((a, b) => (a[0] === f) - (b[0] === f) || this.pz[a[0]] - this.pz[b[0]])) dot(i, r, i === f ? 2 : nowSet.has(i) || i === this.hover ? 1 : 0);

    // names: the row in focus, the rows at the same moment, the nearest rows, then (when asked) every row with a text;
    // a name that would cover one already placed is left out
    if (opt.labels !== 'none') {
      const want = [], seen = new Set(), add = (i, text, strong) => { if (i >= 0 && !seen.has(i) && !hid[c.mod[i]]) { seen.add(i); want.push({ i, text, strong }); } };
      if (f >= 0) add(f, this.name(f), true);
      for (const i of this.now) add(i, this.name(i), false);
      nb.forEach(h => add(h.i, `${h.score.toFixed(3)} · ${this.name(h.i)}`, false));
      if (this.hover >= 0) add(this.hover, this.name(this.hover), false);
      if (opt.labels === 'text') for (const s of [...c.sections].sort((a, b) => (a.part !== 'title') - (b.part !== 'title'))) if (s.labels) for (let r = 0; r < s.count; r++) if (s.labels[r]) add(s.offset + r, this.name(s.offset + r), false);
      g.textBaseline = 'middle'; g.lineJoin = 'round';
      for (const w of want) {
        g.font = (w.strong ? '600 12px ' : '11.5px ') + font;
        const tw = g.measureText(w.text).width, r = (lit.get(w.i) || 3) + 7, x = this.px[w.i], y = this.py[w.i];
        let at = null;                                                      // right of the point, else left, above, below: the first place that is free
        for (const [bx, by] of [[x + r, y], [x - r - tw, y], [x - tw / 2, y - r - 6], [x - tw / 2, y + r + 6], [x + r, y - 14], [x + r, y + 14], [x - r - tw, y - 14], [x - r - tw, y + 14]]) {
          const box = [bx - 2, by - 8, bx + tw + 2, by + 8];
          if (box[0] < 2 || box[2] > W - 2 || box[1] < 2 || box[3] > H - 2) continue;
          if (placed.some(p => box[0] < p[2] && box[2] > p[0] && box[1] < p[3] && box[3] > p[1])) continue;
          at = [bx, by, box]; break;
        }
        if (!at) { if (!w.strong) continue; at = [x + r, y, [x + r - 2, y - 8, x + r + tw + 2, y + 8]]; }
        placed.push(at[2]);
        g.textAlign = 'left'; g.strokeStyle = col.surface; g.lineWidth = 3.5; g.strokeText(w.text, at[0], at[1]);
        g.fillStyle = w.strong ? col.ink : col.ink2; g.fillText(w.text, at[0], at[1]);
      }
    }
  }
}
