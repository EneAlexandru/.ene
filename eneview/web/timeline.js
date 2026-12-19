/* eneview - a timeline: one lane per timeline section, every row a cell on the title's axis clock.
   A lane wears the colour and the shape of its modality; lanes of one modality sit together. Cells tile the lane (a row is
   drawn up to the start of the next one, so overlapping rows stay distinct); the hovered and the selected row also show
   their true span as a bar under the lane. A lane of single frames (the pictures at the cuts) draws each row as a tick at its
   moment and a pale band up to the next one: the tick is the row, the band is how long it stays the last one, and all of it
   can be clicked. The cell under the needle is drawn at full strength in every lane: what the file says about this moment. With scores set, a lane is coloured by score instead (one hue, each lane on its own scale).
   Click a cell = that row, double click = play it, click a lane's name = its section. */
import { cssVar, esc, fmtT, markPath, modColor, modRank, seq } from './util.js';

/* where a row's cell ends: at the start of the next row, never before its own first millisecond; in a lane of single
   frames, at the next row (the last one runs to the end of the title) */
export function cellEnds(l, dur) {
  const n = l.t0.length, end = new Array(n);
  for (let i = 0; i < n; i++) {
    const next = i + 1 < n ? l.t0[i + 1] : dur;
    end[i] = l.instant ? Math.max(next, l.t0[i] + 1) : l.t1[i] > l.t0[i] ? Math.min(l.t1[i], Math.max(next, l.t0[i] + 1)) : Math.max(next, l.t0[i] + 500);
  }
  return end;
}
/* the row of a lane whose cell holds `ms`, or -1 */
export function rowAt(l, ms) {
  if (!l.t0.length) return -1;
  let lo = 0, hi = l.t0.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (l.t0[m] <= ms) lo = m; else hi = m - 1; }
  return ms >= l.t0[lo] && ms < l.end[lo] ? lo : -1;
}

export class Timeline {
  constructor(host, { onPick = null, onPlay = null, onSeek = null, onLane = null, tip = null, labelWidth = 132 } = {}) {
    this.host = host; this.onPick = onPick; this.onPlay = onPlay; this.onSeek = onSeek; this.onLane = onLane; this.tipFn = tip;
    this.L = labelWidth; this.R = 12; this.T = 9; this.H = 22; this.G = 9; this.A = 24;
    this.all = []; this.lanes = []; this.hidden = new Set(); this.marks = {};
    this.dur = 1; this.v0 = 0; this.v1 = 1; this.scores = null; this.needle = null; this.hover = null; this.sel = null;
    host.classList.add('tl-wrap');
    host.innerHTML = '<canvas class="tl"></canvas><div class="tip"></div>';
    this.canvas = host.querySelector('canvas'); this.tip = host.querySelector('.tip');
    const c = this.canvas;
    c.addEventListener('mousemove', e => this._move(e));
    c.addEventListener('mouseleave', () => { this.tip.style.display = 'none'; clearTimeout(this._tipT); if (this.hover) { this.hover = null; this.draw(); } });
    c.addEventListener('mousedown', e => { this._down = { x: e.clientX, v0: this.v0, v1: this.v1, moved: false }; });
    window.addEventListener('mouseup', () => { setTimeout(() => this._down = null, 0); });
    window.addEventListener('mousemove', e => {
      const d = this._down; if (!d || !c.isConnected) return;
      if (Math.abs(e.clientX - d.x) > 4) d.moved = true;
      if (d.moved && (d.v1 - d.v0) < this.dur) { const dt = (d.x - e.clientX) / this._pw() * (d.v1 - d.v0); this.setView(d.v0 + dt, d.v1 + dt); }
    });
    c.addEventListener('click', e => {
      if (this._down && this._down.moved) return;
      const h = this._hit(e); if (!h) return;
      if (h.gutter) { if (this.onLane) this.onLane(h.lane); }
      else if (h.cell != null) { if (this.onPick) this.onPick(h.lane, h.cell, e); }
      else if (this.onSeek) this.onSeek(h.ms);
    });
    c.addEventListener('dblclick', e => { const h = this._hit(e); if (h && h.cell != null && this.onPlay) this.onPlay(h.lane, h.cell); else if (!h || !h.gutter) this.fit(); });
    c.addEventListener('wheel', e => {
      if (!e.ctrlKey && !e.shiftKey) return;
      e.preventDefault();
      const r = c.getBoundingClientRect(), ms = this._ms(e.clientX - r.left);
      if (e.ctrlKey) this.zoom(e.deltaY < 0 ? 1 / 1.4 : 1.4, ms);
      else { const dt = (e.deltaY || e.deltaX) / this._pw() * (this.v1 - this.v0); this.setView(this.v0 + dt, this.v1 + dt); }
    }, { passive: false });
    this._ro = new ResizeObserver(() => this.draw()); this._ro.observe(host);
  }

  /* lanes: [{key, id, version, modality, count, t0: [], t1: [], label?}] in ms on the axis */
  setLanes(lanes, dur) {
    this.dur = Math.max(1, dur || 1);
    this.all = lanes.map((l, k) => ({ ...l, end: cellEnds(l, this.dur), _k: k })).sort((a, b) => modRank(a.modality) - modRank(b.modality) || a._k - b._k);
    this.scores = null; this.hover = null; this.v0 = 0; this.v1 = this.dur;
    this._show();
  }
  _show() { this.lanes = this.all.filter(l => !this.hidden.has(l.modality)); this.draw(); }
  /* modalities whose lanes are not drawn */
  setHidden(set) { this.hidden = new Set(set); this._show(); }
  /* map: {key: {v: [score per row], min, max, top: [row, ...]}} or null */
  setScores(map) { this.scores = map; if (map) for (const k in map) map[k].topSet = new Set(map[k].top || []); this.draw(); }
  /* rows pointed at from elsewhere (the neighbours of the row in focus): [{key, i}] */
  setMarks(list) { this.marks = {}; for (const m of list || []) (this.marks[m.key] ||= []).push(m.i); this.draw(); }
  setNeedle(ms) { this.needle = ms; this.draw(); }
  setSel(key, i) { this.sel = key == null ? null : { key, i }; this.draw(); }
  setView(a, b) { const w = Math.min(b - a, this.dur); a = Math.max(0, Math.min(a, this.dur - w)); this.v0 = a; this.v1 = a + w; this.draw(); }
  zoom(f, at) { const w = Math.max(Math.min((this.v1 - this.v0) * f, this.dur), 200); at = at ?? (this.v0 + this.v1) / 2; const r = (at - this.v0) / (this.v1 - this.v0); this.setView(at - r * w, at - r * w + w); }
  fit() { this.setView(0, this.dur); }
  reveal(ms) { if (ms < this.v0 || ms > this.v1) { const w = this.v1 - this.v0; this.setView(ms - w / 2, ms + w / 2); } }

  _pw() { return Math.max(1, (this.canvas.clientWidth || 800) - this.L - this.R); }
  _x(ms) { return this.L + (ms - this.v0) / (this.v1 - this.v0) * this._pw(); }
  _ms(x) { return this.v0 + (x - this.L) / this._pw() * (this.v1 - this.v0); }
  _first(lane, ms) { let lo = 0, hi = lane.t0.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (lane.t0[m] <= ms) lo = m; else hi = m - 1; } return lo; }

  _hit(e) {
    const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const li = Math.floor((y - this.T) / (this.H + this.G)), lane = this.lanes[li], inLane = lane && y - this.T - li * (this.H + this.G) <= this.H && y >= this.T;
    if (x < this.L) return inLane ? { gutter: true, lane } : null;
    if (x > this.L + this._pw()) return null;
    const ms = this._ms(x);
    if (!inLane) return { ms, x, y };
    const i = this._first(lane, ms);
    return lane.t0.length && ms >= lane.t0[i] && ms < lane.end[i] ? { ms, x, y, lane, cell: i } : { ms, x, y };
  }

  _move(e) {
    if (this._down && this._down.moved) return;
    const h = this._hit(e);
    this.canvas.style.cursor = h && (h.gutter || h.cell != null) ? 'pointer' : 'crosshair';
    if (!h || h.cell == null) { this.tip.style.display = 'none'; clearTimeout(this._tipT); const had = this.hover; this.hover = h && h.gutter ? { key: h.lane.key, i: -1 } : null; if (had || this.hover) this.draw(); return; }
    if (!this.hover || this.hover.key !== h.lane.key || this.hover.i !== h.cell) {
      this.hover = { key: h.lane.key, i: h.cell }; this.draw();
      const l = h.lane, i = h.cell, sc = this.scores && this.scores[l.key];
      this.tip.innerHTML = `<b>${esc(l.id)}</b> #${i} · ${fmtT(l.t0[i], true)}${l.t1[i] - l.t0[i] > 100 ? ' – ' + fmtT(l.t1[i], true) : ''}` +
        (sc && sc.v[i] != null ? ` · score <b>${sc.v[i].toFixed(3)}</b>${sc.topSet.has(i) ? ' · top' : ''}` : '') + (this.tipFn ? this.tipFn(l, i) : '');
      this.tip.style.display = 'block';
      clearTimeout(this._tipT);                                   // a picture is asked for once the pointer rests on the cell
      this._tipT = setTimeout(() => { for (const im of this.tip.querySelectorAll('img[data-src]')) { im.src = im.dataset.src; im.removeAttribute('data-src'); } }, 160);
    }
    const w = this.host.getBoundingClientRect().width;
    this.tip.style.left = Math.max(0, Math.min(h.x + 14, w - 330)) + 'px'; this.tip.style.top = (h.y + 18) + 'px';
  }

  draw() {
    const c = this.canvas; if (!c || !c.isConnected || !c.offsetParent) return;
    const W = c.clientWidth || 800, Hc = this.T + this.lanes.length * (this.H + this.G) + this.A, dpr = devicePixelRatio || 1;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(Hc * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(Hc * dpr); c.style.height = Hc + 'px'; }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const col = { surface: cssVar('--surface'), surface2: cssVar('--surface-2'), grid: cssVar('--grid'), axis: cssVar('--axis'), muted: cssVar('--muted'), ink: cssVar('--ink'), ink2: cssVar('--ink-2') };
    g.fillStyle = col.surface; g.fillRect(0, 0, W, Hc);
    const font = cssVar('--font'); g.textBaseline = 'middle';
    const x0p = this.L, x1p = W - this.R, nd = this.needle, at = nd == null ? null : nd + 0.5;      // the lanes' times are rounded to the millisecond, the needle is not
    this.lanes.forEach((l, li) => {
      const y = this.T + li * (this.H + this.G), sc = this.scores && this.scores[l.key], mc = modColor(l.modality), my = y + this.H / 2;
      const isSel = this.sel && this.sel.key === l.key, isHov = this.hover && this.hover.key === l.key;
      if (isSel || (isHov && this.hover.i < 0)) { g.fillStyle = col.surface2; g.fillRect(0, y - 2, this.L - 4, this.H + 4); }
      g.fillStyle = g.strokeStyle = mc; markPath(g, l.modality, 10, my, 4.5);
      if (l.modality === 'mixed') { g.lineWidth = 2; g.stroke(); } else g.fill();
      g.font = (isSel ? '600 ' : '') + '12px ' + font; g.fillStyle = isSel ? col.ink : col.ink2; g.textAlign = 'left';
      let label = l.label || l.id; while (label.length > 3 && g.measureText(label).width > this.L - 30) label = label.slice(0, -2);
      g.fillText(label === (l.label || l.id) ? label : label + '…', 21, my);
      const n = l.t0.length; if (!n) return;
      const rng = sc ? Math.max(sc.max - sc.min, 1e-6) : 1;
      g.save(); g.beginPath(); g.rect(x0p, y - 7, x1p - x0p, this.H + 12); g.clip();
      for (let i = this._first(l, this.v0); i < n && l.t0[i] <= this.v1; i++) {
        const a = this._x(l.t0[i]), b = this._x(l.end[i]), w = b - a;
        const scored = sc && sc.v[i] != null, now = at != null && at >= l.t0[i] && at < l.end[i], hov = this.hover && this.hover.key === l.key && this.hover.i === i;
        g.fillStyle = scored ? seq((sc.v[i] - sc.min) / rng) : mc;
        if (l.instant) {                                                                    // the band up to the next row, then the row itself
          g.globalAlpha = scored ? 1 : now || hov ? 0.55 : 0.2; g.fillRect(w > 3 ? a + 1 : a, y + 3, w > 3 ? w - 2 : Math.max(w, 1), this.H - 6);
          g.globalAlpha = 1; g.fillRect(a, y, Math.max(3, Math.min(this._x(l.t1[i]) - a, w)), this.H);
          continue;
        }
        g.globalAlpha = scored || now || hov ? 1 : sc ? 0.3 : 0.74;
        g.fillRect(w > 3 ? a + 1 : a, y, w > 3 ? w - 2 : Math.max(w, 1), this.H);          // a 2 px surface gap between cells
        g.globalAlpha = 1;
      }
      if (sc) for (const i of sc.topSet) { if (i >= n) continue; const a = this._x(l.t0[i]), b = this._x(l.end[i]); g.strokeStyle = col.ink; g.lineWidth = 1.5; g.strokeRect(a + 1, y + 1, Math.max(b - a - 2, 1), this.H - 2); }
      g.fillStyle = col.ink;
      for (const i of this.marks[l.key] || []) if (i < n) { const x = (this._x(l.t0[i]) + this._x(l.end[i])) / 2; g.beginPath(); g.moveTo(x - 4, y - 7); g.lineTo(x + 4, y - 7); g.lineTo(x, y - 1); g.closePath(); g.fill(); }   // pointed at: a wedge above the cell
      for (const h of [this.hover, this.sel]) if (h && h.key === l.key && h.i >= 0 && h.i < n) {
        const a = this._x(l.t0[h.i]), b = this._x(l.end[h.i]), e = this._x(l.t1[h.i]), w = Math.max(b - a, 2);
        g.strokeStyle = col.surface; g.lineWidth = 4; g.strokeRect(a, y, w, this.H);              // a ring of the surface, then of ink: it reads on every lane colour
        g.strokeStyle = g.fillStyle = col.ink; g.lineWidth = h === this.sel ? 2 : 1; g.strokeRect(a, y, w, this.H);
        g.fillRect(a, y + this.H + 2, Math.max(e - a, 2), 2);                                  // the row's true span
      }
      g.restore();
    });
    // time axis
    const y0 = this.T + this.lanes.length * (this.H + this.G), span = (this.v1 - this.v0) / 1000, pxPerS = (x1p - x0p) / span;
    const step = [0.04, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200].find(s => s * pxPerS >= 72) || 7200;
    g.font = '12px ' + font;
    g.strokeStyle = col.axis; g.lineWidth = 1; g.beginPath(); g.moveTo(x0p, y0 + 0.5); g.lineTo(x1p, y0 + 0.5); g.stroke();
    g.fillStyle = col.muted; g.textAlign = 'center';
    for (let s = Math.ceil(this.v0 / 1000 / step) * step; s <= this.v1 / 1000 + 1e-9; s += step) { const x = this._x(s * 1000); g.beginPath(); g.moveTo(x + 0.5, y0); g.lineTo(x + 0.5, y0 + 4); g.stroke(); g.fillText(fmtT(s * 1000, step < 1), x, y0 + 14); }
    if (nd != null && nd >= this.v0 && nd <= this.v1) {                                           // the needle: ink on a halo of the surface, so it reads on every lane colour
      const x = this._x(nd);
      g.strokeStyle = col.surface; g.lineWidth = 4; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, y0); g.stroke();
      g.strokeStyle = g.fillStyle = col.ink; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, y0); g.stroke();
      g.beginPath(); g.moveTo(x - 5, 0); g.lineTo(x + 5, 0); g.lineTo(x, 7); g.closePath(); g.fill();
    }
  }
}

/* the toolbar every timeline gets: zoom, fit, and what the pointer does */
export function timelineTools(tl) {
  const d = document.createElement('div'); d.className = 'tl-tools';
  d.innerHTML = '<button class="btn ghost small" data-z="0.5" title="zoom in (Ctrl + wheel)">+</button><button class="btn ghost small" data-z="2" title="zoom out">−</button><button class="btn ghost small" data-z="fit" title="show everything">fit</button><span class="small muted">click a cell = that row · double click = play it · click the axis = seek · Ctrl + wheel = zoom · drag = pan</span>';
  d.querySelectorAll('button').forEach(b => b.onclick = () => b.dataset.z === 'fit' ? tl.fit() : tl.zoom(+b.dataset.z));
  return d;
}
