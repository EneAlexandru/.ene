/* eneview - the rows of one section: a virtualized table (one line per vector: where it is, what it shows, its text) or a
   grid of pictures. Only the rows in view exist in the page; a picture is asked for once scrolling has paused. */
import { api, debounce, el, esc, fmtDur, fmtN, fmtT, frameUrl, qs, seq, toast, waveUrl } from './util.js';

const RH = 56, TILE = 172;

export class RowsView {
  /* e: entry summary; sec: section (static); ver: its version (with media); data: /rows columns */
  constructor(host, { e, sec, ver, data, onPick, onPlay }) {
    Object.assign(this, { host, e, sec, ver, data, onPick, onPlay });
    this.n = data.count; this.timeline = !!data.timeline; this.mode = 'table'; this.sel = null; this.scores = null; this.filter = '';
    const m = ver && ver.media;
    this.canV = !!(m && m.path && m.has_video); this.canA = !!(m && m.path && m.has_audio);
    this.offAxis = this.timeline && data.t0.some((t, i) => Math.abs(t - data.v0[i]) > 1);        // the version is not on the axis clock
    this.order = Int32Array.from({ length: this.n }, (_, i) => i);
    this.live = new Map();
    host.innerHTML = '<div class="vwrap"><div class="vhead"></div><div class="vspace"></div></div>';
    this.wrap = host.firstElementChild; this.head = this.wrap.firstElementChild; this.space = this.wrap.lastElementChild;
    this.wrap.dataset.mod = sec.modality;
    this.wrap.addEventListener('scroll', () => this._render());
    this.space.addEventListener('click', ev => {
      const r = ev.target.closest('[data-i]'); if (!r) return;
      const i = +r.dataset.i;
      if (ev.target.closest('.playbtn')) this.onPlay(i); else this.onPick(i);
    });
    this._ro = new ResizeObserver(() => this._layout()); this._ro.observe(this.wrap);
    this._loadImgs = debounce(() => { for (const im of this.space.querySelectorAll('img[data-src]')) { im.src = im.dataset.src; im.removeAttribute('data-src'); } }, 140);
    this._layout();
  }

  get hasPreview() { return this.timeline && (this.canV || (this.canA && this.sec.modality === 'audio')); }
  get canGrid() { return this.timeline && this.canV; }

  _cols() {
    const c = [['#', '52px', 'r']];
    if (this.timeline) {
      c.push(['time', '96px', 'r'], ['length', '70px', 'r'], ['frames', '128px', 'r']);
      if (this.offAxis) c.push(['on the axis', '96px', 'r']);
      if (this.hasPreview) c.push(['', this.sec.modality === 'video' ? '246px' : this.sec.modality === 'audio' ? '200px' : '82px', '']);
    }
    c.push([this.data.text ? 'text' : '', 'minmax(80px, 1fr)', '']);
    if (this.scores) c.push(['cosine', '112px', '']);
    if (this.timeline && (this.canV || this.canA)) c.push(['', '30px', '']);
    return c;
  }

  _layout(force = true) {
    const w = this.wrap.clientWidth;
    if (this.mode === 'grid') {
      this.perRow = Math.max(1, Math.floor((w - 8) / TILE)); this.tw = (w - 8) / this.perRow; this.th = (this.tw - 8) * 9 / 16 + 30;
      this.head.style.display = 'none';
      this.space.style.height = Math.ceil(this.order.length / this.perRow) * this.th + 'px';
    } else {
      const cols = this._cols(); this.tpl = cols.map(c => c[1]).join(' ');
      this.head.style.display = ''; this.head.style.gridTemplateColumns = this.tpl;
      this.head.innerHTML = cols.map(c => `<div class="${c[2]}">${c[0]}</div>`).join('');
      this.space.style.height = this.order.length * RH + 'px';
    }
    if (force) { for (const x of this.live.values()) x.remove(); this.live.clear(); }
    this._render();
  }

  _preview(i) {
    const d = this.data, v = this.ver.id, e = this.e.id, m = this.sec.modality;
    if (!this.hasPreview) return '';
    if (m === 'audio' && this.canA) return `<div class="pv"><img class="wave" data-src="${waveUrl(e, v, d.v0[i], d.v1[i], 400, 80)}" alt=""></div>`;
    if (!this.canV) return '<div class="pv"></div>';
    const f0 = d.f0[i], f1 = Math.max(d.f1[i] - 1, f0);
    const fs = m === 'video' && f1 > f0 ? [f0, Math.floor((f0 + f1) / 2), f1] : [f0];
    return `<div class="pv">${fs.map(f => `<img data-src="${frameUrl(e, v, f, 160)}" alt="">`).join('')}</div>`;
  }

  _row(k) {
    const i = this.order[k], d = this.data;
    if (this.mode === 'grid') {
      const x = el(`<div class="vtile ${i === this.sel ? 'sel' : ''}" data-i="${i}" style="width:${this.tw}px;height:${this.th}px;left:${(k % this.perRow) * this.tw + 4}px;top:${Math.floor(k / this.perRow) * this.th}px">
        <img data-src="${frameUrl(this.e.id, this.ver.id, d.f0[i], 320)}" alt=""><div>#${i} · ${fmtT(d.v0[i], true)}${this.scores ? ' · ' + this.scores[i].toFixed(3) : ''}</div></div>`);
      return x;
    }
    let h = `<div class="r muted">${i}</div>`;
    if (this.timeline) {
      h += `<div class="r" title="in the version's own file">${fmtT(d.v0[i], true)}</div><div class="r">${fmtDur(d.v1[i] - d.v0[i])}</div><div class="r mono small">[${fmtN(d.f0[i])}, ${fmtN(d.f1[i])})</div>`;
      if (this.offAxis) h += `<div class="r" title="axis frames [${d.a0[i]}, ${d.a1[i]})">${fmtT(d.t0[i], true)}</div>`;
      if (this.hasPreview) h += this._preview(i);
    }
    h += `<div class="tx">${d.text ? esc(d.text[i]) : ''}</div>`;
    if (this.scores) { const s = this.scores[i], r = Math.max(this.smax - this.smin, 1e-6); h += `<div class="sc"><i style="background:${seq((s - this.smin) / r)}"></i><span class="num">${s.toFixed(4)}</span></div>`; }
    if (this.timeline && (this.canV || this.canA)) h += '<div><button class="playbtn" title="play this span">▶</button></div>';
    return el(`<div class="vrow ${i === this.sel ? 'sel' : ''}" data-i="${i}" style="top:${k * RH}px;grid-template-columns:${this.tpl}">${h}</div>`);
  }

  _render() {
    const top = this.wrap.scrollTop, h = this.wrap.clientHeight || 400, n = this.order.length;
    let a, b;
    if (this.mode === 'grid') { a = Math.max(0, Math.floor(top / this.th) - 2) * this.perRow; b = Math.min(n, (Math.ceil((top + h) / this.th) + 2) * this.perRow); }
    else { a = Math.max(0, Math.floor(top / RH) - 6); b = Math.min(n, Math.ceil((top + h) / RH) + 6); }
    for (const [k, x] of this.live) if (k < a || k >= b) { x.remove(); this.live.delete(k); }
    for (let k = a; k < b; k++) if (!this.live.has(k)) { const x = this._row(k); this.space.appendChild(x); this.live.set(k, x); }
    this._loadImgs();
  }

  setMode(mode) { this.mode = mode === 'grid' && this.canGrid ? 'grid' : 'table'; this.wrap.scrollTop = 0; this._layout(); if (this.sel != null) this.select(this.sel, true); }

  _reorder() {
    let idx = [...Array(this.n).keys()];
    if (this.filter && this.data.text) { const f = this.filter; idx = idx.filter(i => (this.data.text[i] || '').toLowerCase().includes(f)); }
    if (this.scores) idx.sort((x, y) => this.scores[y] - this.scores[x]);
    this.order = Int32Array.from(idx); this.wrap.scrollTop = 0; this._layout();
    return idx.length;
  }
  setFilter(text) { this.filter = (text || '').trim().toLowerCase(); return this._reorder(); }

  /* order by similarity to a row of this section (null: back to the order of the file) */
  async sortBySimilarity(i) {
    if (i == null) { this.scores = null; this._reorder(); return; }
    try {
      const r = await api('/api/similar?' + qs({ id: this.e.id, s: this.sec.id, v: this.sec.version, i, ids: this.e.id, k: 1, full: true }));
      const own = r.entries[0].sections.find(s => s.key === this.sec.key);
      this.scores = own.scores; this.smin = own.min; this.smax = own.max; this.probe = i;
      this._reorder();
    } catch (err) { toast(err.message); }
  }

  select(i, reveal = true) {
    this.sel = i;
    for (const x of this.live.values()) x.classList.toggle('sel', +x.dataset.i === i);
    if (i == null || !reveal) return;
    const k = this.order.indexOf(i); if (k < 0) return;
    const y = this.mode === 'grid' ? Math.floor(k / this.perRow) * this.th : k * RH, hh = this.mode === 'grid' ? this.th : RH, pad = this.mode === 'grid' ? 0 : 28;
    if (y < this.wrap.scrollTop) this.wrap.scrollTop = y; else if (y + hh + pad > this.wrap.scrollTop + this.wrap.clientHeight) this.wrap.scrollTop = y + hh + pad - this.wrap.clientHeight;
  }

  destroy() { this._ro.disconnect(); this.host.innerHTML = ''; }
}
