/* eneview - the player of one version's source file.
   Two ways to play, one interface (seek / playRange / ms):
   - direct: the browser gets the file itself (Range requests), seeking is the element's own;
   - stream: the server transcodes from the position asked for; a stream cannot be seeked, so seeking asks for a new stream
     and the position is `base + currentTime`.
   A direct source the browser turns out not to decode (MediaError 3 / 4) falls back to the stream. */
import { el, esc, fmtT, frameAtUrl } from './util.js';

export class Player {
  constructor(host, { small = false, onTime = null, onUserSeek = null, onLocate = null, onState = null } = {}) {
    this.host = host; this.small = small; this.onTime = onTime; this.onUserSeek = onUserSeek; this.onLocate = onLocate; this.onState = onState;
    this.entry = null; this.ver = null; this.mode = null; this.base = 0; this.lo = null; this.hi = null; this.loop = false; this.raf = 0; this.pending = null;
    host.innerHTML = '';
  }

  /* ver: a version of an entry's summary ({id, fps, duration_ms, media: {path, mode, has_video, ...}}) */
  setSource(entry, ver) {
    this.destroy();
    this.entry = entry; this.ver = ver;
    const m = ver && ver.media;
    if (!m || !m.path) {
      this.mode = null;
      this.host.innerHTML = `<div class="noview"><div style="text-align:center;padding:12px"><div>${esc(m && m.note ? m.note : 'no source file')}</div>${this.onLocate && ver ? '<button class="btn ghost small" style="margin-top:8px">Locate the file…</button>' : ''}</div></div>`;
      const b = this.host.querySelector('button'); if (b) b.onclick = () => this.onLocate(entry, ver);
      return;
    }
    this.mode = m.mode === 'direct' ? 'direct' : 'stream';
    this.dur = ver.duration_ms || 0;
    this.root = el(`<div class="pl ${this.small ? 'small' : ''}"><video playsinline preload="metadata"></video>
      <div class="pl-bar"><button class="pp" title="play / pause">▶</button><input type="range" min="0" max="1000" step="1" value="0"><span class="t"></span>
      <button class="txt lp" title="repeat the span">loop</button><button class="txt whole" title="play the whole file, not only the row's span">whole</button><button class="mu" title="mute">🔊</button></div>
      <div class="pl-note"></div></div>`);
    this.host.appendChild(this.root);
    const v = this.video = this.root.querySelector('video'), bar = this.root.querySelector('.pl-bar');
    this.slider = bar.querySelector('input'); this.tlabel = bar.querySelector('.t'); this.note = this.root.querySelector('.pl-note');
    bar.querySelector('.pp').onclick = () => this.toggle();
    bar.querySelector('.mu').onclick = e => { v.muted = !v.muted; e.target.textContent = v.muted ? '🔇' : '🔊'; };
    bar.querySelector('.lp').onclick = e => { this.loop = !this.loop; e.target.classList.toggle('on', this.loop); };
    bar.querySelector('.whole').onclick = () => { const at = this.ms; this.setRange(null, null); this.seek(at, !v.paused); };
    this.slider.oninput = () => { this._label(+this.slider.value); if (this.mode === 'direct') this._seekDirect(+this.slider.value); };
    this.slider.onchange = () => { this.seek(+this.slider.value, !v.paused); if (this.onUserSeek) this.onUserSeek(+this.slider.value); };
    v.onclick = () => this.toggle();
    v.addEventListener('play', () => { bar.querySelector('.pp').textContent = '⏸'; this._tick(); if (this.onState) this.onState(true); });
    v.addEventListener('pause', () => { bar.querySelector('.pp').textContent = '▶'; if (this.onState) this.onState(false); });
    v.addEventListener('seeked', () => this._update());
    v.addEventListener('ended', () => { if (this.loop && this.lo != null) this.seek(this.lo, true); });
    v.addEventListener('error', () => this._error());
    v.addEventListener('loadedmetadata', () => { if (this.mode === 'direct' && this.pending != null) { v.currentTime = this.pending / 1000; this.pending = null; } });
    this._mode();
    this.setRange(null, null);
    if (m.has_video) v.poster = frameAtUrl(entry, ver.id, 0, 640);
    if (this.mode === 'direct') v.src = `/media/${entry}/${ver.id}/file`;
    this._label(0);
  }

  _mode() { if (this.note) this.note.textContent = this.mode === 'direct' ? 'played from the file itself' : 'transcoded on the fly (H.264, at most 720 lines; AAC)'; }
  _label(ms) { if (this.tlabel) this.tlabel.textContent = `${fmtT(ms, true)} / ${fmtT(this.hi ?? this.dur)}`; }
  get lowBound() { return this.lo ?? 0; }
  get highBound() { return this.hi ?? this.dur; }
  get ms() { if (!this.video) return 0; return this.mode === 'stream' ? (this.video.src ? this.base + this.video.currentTime * 1000 : this.base) : this.video.currentTime * 1000; }
  get playing() { return !!this.video && !this.video.paused; }

  /* the span the slider covers and playback stops at; null = the whole file */
  setRange(lo, hi) {
    this.lo = lo; this.hi = hi;
    if (!this.slider) return;
    this.slider.min = Math.floor(this.lowBound); this.slider.max = Math.ceil(Math.max(this.highBound, this.lowBound + 1));
    this.root.querySelector('.whole').style.display = lo == null ? 'none' : '';
    this.root.querySelector('.lp').style.display = lo == null ? 'none' : '';
  }

  _seekDirect(ms) { const v = this.video; if (v.readyState >= 1) v.currentTime = ms / 1000; else this.pending = ms; }

  seek(ms, play = false) {
    if (!this.video) return;
    ms = Math.max(0, Math.min(ms, this.dur || ms));
    const v = this.video;
    if (this.mode === 'direct') { this._seekDirect(ms); if (play) v.play().catch(() => { }); }
    else {
      this.base = ms;
      if (play) { v.src = `/media/${this.entry}/${this.ver.id}/stream?ms0=${ms.toFixed(1)}` + (this.hi != null ? `&ms1=${this.hi.toFixed(1)}` : ''); v.play().catch(() => { }); }
      else { v.removeAttribute('src'); v.load(); if (this.ver.media.has_video) v.poster = frameAtUrl(this.entry, this.ver.id, ms, 640); }
    }
    this.slider.value = ms; this._label(ms);
    if (this.onTime) this.onTime(ms);
  }

  playRange(lo, hi, play = true) { this.setRange(lo, hi); this.seek(lo, play); }
  play() { if (!this.video) return; if (this.mode === 'stream' && !this.video.src) return this.seek(this.base, true); if (this.hi != null && this.ms >= this.hi - 30) return this.seek(this.lo ?? 0, true); this.video.play().catch(() => { }); }
  pause() { if (this.video) this.video.pause(); }
  toggle() { if (!this.video) return; if (this.video.paused) this.play(); else this.pause(); }

  _update() {
    if (!this.video) return;
    const ms = this.ms;
    if (document.activeElement !== this.slider) this.slider.value = ms;
    this._label(ms);
    if (this.onTime) this.onTime(ms);
    if (this.mode === 'direct' && this.hi != null && !this.video.paused && ms >= this.hi) {
      if (this.loop) this._seekDirect(this.lo ?? 0);
      else { this.video.pause(); this.video.currentTime = Math.max(this.lo ?? 0, this.hi - 15) / 1000; }   // rest on the last frame of the span, not on the first of what follows
    }
  }
  _tick() { cancelAnimationFrame(this.raf); const step = () => { if (!this.video || this.video.paused) return; this._update(); this.raf = requestAnimationFrame(step); }; this.raf = requestAnimationFrame(step); }

  _error() {
    const v = this.video, code = v.error ? v.error.code : 0;
    if (!v.getAttribute('src')) return;
    if (this.mode === 'direct' && (code === 3 || code === 4)) {       // the browser cannot decode this file after all
      const at = v.currentTime * 1000 || this.pending || this.lowBound, was = !v.paused;
      this.mode = 'stream'; this._mode(); this.note.textContent += ' — this browser could not decode the file itself';
      this.seek(at, was);
    } else if (code) this.note.textContent = 'playback failed' + (v.error.message ? ': ' + v.error.message : ` (media error ${code})`);
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    if (this.video) { this.video.pause(); this.video.removeAttribute('src'); this.video.load(); }   // drops the connection: the server stops transcoding
    this.video = this.slider = this.root = this.note = this.tlabel = null;
    this.host.innerHTML = '';
  }
}
