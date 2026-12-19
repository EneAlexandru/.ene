/* eneview - the right pane: one row. What it shows or plays, where it is in every unit, where it comes from, its vector,
   what else the file says about the same moment, and the rows nearest to it. */
import { $, api, audioUrl, divRGB, esc, fmtB, fmtDur, fmtN, fmtT, frameUrl, emit, modIcon, on, qs, versionToAxisMs, waveUrl } from './util.js';
import { S, entry, sectionOf, select, version } from './store.js';
import { locate } from './importer.js';

let host, token = 0, cued = '', simScope = 'title', simMod = '';

const kv = rows => '<dl class="kv">' + rows.filter(Boolean).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('') + '</dl>';
const cosTxt = c => c == null ? '—' : c.toFixed(4);

function stop() { const au = host && host.querySelector('audio'); if (au) au.pause(); }

function hint() {
  stop();
  const e = entry(S.sel.entry), sec = e && sectionOf(e, S.sel.key);
  if (!e) { host.innerHTML = '<div class="empty">Select a title on the left.</div>'; return; }
  if (!sec) { host.innerHTML = `<div class="insp"><div class="insp-head"><div class="ttl">${esc(e.name)}</div></div><div class="empty">Select a section, or click a cell of the timeline, to see one row.</div></div>`; return; }
  host.innerHTML = `<div class="insp"><div class="insp-head" data-mod="${esc(sec.modality)}"><div class="ttl">${modIcon(sec.modality)} ${esc(sec.id)}</div></div>
    ${kv([['part', sec.part], ['role', esc(sec.role)], ['modality', sec.modality], sec.lang && ['language', esc(sec.lang)], ['rows', fmtN(sec.count)], ['key', `<code>${esc(sec.space)}/${sec.quant}/${sec.dim}</code>`]])}
    <div class="empty">Select a row to see what it shows and where it is.</div></div>`;
}

/* what the row shows. The picture and the sound of a row are played in the title's player (the centre), in the row's own
   version: this pane asks for it (`cue`) and adds what that player does not show: the exact frame of a picture row, the
   first, middle and last frame of a sequence, the waveform of a sound row and its sound alone. */
function preview(box, e, ver, d, play) {
  const sp = d.span, m = ver && ver.media, mod = d.section.modality;
  const canV = !!(m && m.path && m.has_video), canA = !!(m && m.path && m.has_audio);
  if (!sp) { box.innerHTML = d.text == null ? '<div class="small muted">A row of the title part: it has no time and no stored text.</div>' : ''; return; }
  if (!canV && !canA) {
    box.innerHTML = `<div class="noview"><div style="text-align:center;padding:12px">${esc(m && m.note || 'no source file')}<br>${S.status.local ? '<button class="btn ghost small" style="margin-top:8px">Locate the file…</button>' : ''}</div></div>`;
    const b = box.querySelector('button'); if (b) b.onclick = () => locate(e.id, ver);
    return;
  }
  const toAxis = ms => versionToAxisMs(ms, ver, e.axis_fps), still = mod === 'image', hi = still ? null : sp.v1;      // a picture row plays on from its frame, any other row plays its span
  const id = `${e.id}|${d.key}|${d.i}`;
  const go = on => emit('cue', { version: ver.id, lo: sp.v0, hi, play: on });
  let h = '';
  if (still && canV) h += `<img class="big" src="${frameUrl(e.id, ver.id, sp.f0, 960)}" alt="frame ${sp.f0}" title="play from here"><div class="small muted" style="margin-top:4px">frame ${fmtN(sp.f0)} of the source</div>`;
  else if (mod !== 'audio' && canV) { const f1 = Math.max(sp.f1 - 1, sp.f0); h += `<div class="stills" title="first, middle and last frame of the span: click to play it">${[...new Set([sp.f0, Math.floor((sp.f0 + f1) / 2), f1])].map(f => `<img loading="lazy" src="${frameUrl(e.id, ver.id, f, 240)}" alt="frame ${f}">`).join('')}</div>`; }
  if (mod === 'audio' && canA) h += `<div class="wavebox" title="the sound of this row alone: click to play from there"><img src="${waveUrl(e.id, ver.id, sp.v0, sp.v1, 800, 160)}" alt="waveform"><i></i></div>
      <audio controls preload="metadata" src="${audioUrl(e.id, ver.id, sp.v0, sp.v1)}"></audio>`;
  h += `<div class="row" style="gap:8px;margin-top:8px"><button class="btn small" id="i-play">▶ Play ${still ? 'from here' : canV ? 'video' : 'sound'}</button>
    <span class="small muted">${still ? 'the film, from this frame' : `this row's span${mod === 'audio' && canV ? ', with the picture' : ''}`} · in the player</span></div>`;
  box.innerHTML = h;
  $('#i-play', box).onclick = () => go(true);
  for (const im of box.querySelectorAll('img.big, .stills img')) im.onclick = () => go(true);
  const au = box.querySelector('audio');
  if (au) {
    const needle = box.querySelector('.wavebox i'), len = sp.v1 - sp.v0;
    const tick = () => { needle.style.left = Math.min(100, au.currentTime * 1000 / len * 100) + '%'; emit('needle', toAxis(sp.v0 + au.currentTime * 1000), !au.paused); };
    au.ontimeupdate = tick;
    au.onplay = () => { emit('transport', 'pause'); const step = () => { if (!au.isConnected || au.paused) return; tick(); requestAnimationFrame(step); }; requestAnimationFrame(step); };   // one sound at a time; the needle moves with the sound, not four times a second
    au.onpause = tick;
    box.querySelector('.wavebox').onclick = ev => { const r = ev.currentTarget.getBoundingClientRect(); au.currentTime = (ev.clientX - r.left) / r.width * len / 1000; au.play().catch(() => { }); };
  }
  if (play || id !== cued) { cued = id; go(play); }       // once per row: showing the same row again (a new theme, a located file) does not rewind what plays
}

function strip(canvas, values, tipEl) {
  const n = values.length, mx = Math.max(1e-9, ...values.map(Math.abs));
  canvas.width = n; canvas.height = 1;
  const g = canvas.getContext('2d'), im = g.createImageData(n, 1);
  for (let j = 0; j < n; j++) { const c = divRGB(values[j] / mx); im.data.set([c[0], c[1], c[2], 255], j * 4); }
  g.putImageData(im, 0, 0);
  canvas.onmousemove = ev => { const r = canvas.getBoundingClientRect(), j = Math.max(0, Math.min(n - 1, Math.floor((ev.clientX - r.left) / r.width * n))); tipEl.textContent = `component ${j}: ${values[j].toFixed(4)}`; };
  canvas.onmouseleave = () => { tipEl.textContent = `scaled to ± ${mx.toFixed(3)}, the largest component`; };
  canvas.onmouseleave();
}

function miniHit(h, e2, label) {
  const sp = h.span, ver = e2 && version(e2, h.version), m = ver && ver.media, thumb = sp && m && m.path && m.has_video;
  return `<div class="mini ${thumb ? '' : 'nothumb'}" data-e="${e2 ? e2.id : ''}" data-k="${esc(h.key)}" data-i="${h.i}">
    ${thumb ? `<img loading="lazy" src="${frameUrl(e2.id, ver.id, sp.f0, 160)}" alt="">` : ''}
    <div style="min-width:0"><div class="l1">${h.score == null ? '' : `<b>${h.score.toFixed(3)}</b>`}${modIcon(h.modality)}<span>${esc(h.id)} #${h.i}</span>${sp ? `<span class="muted">${fmtT(sp.t0)}</span>` : ''}</div>
    <div class="l2">${esc(label != null ? label : h.text || '')}</div></div></div>`;
}

async function similar(e, d, t) {
  const box = $('#sim-list', host); if (!box) return;
  box.innerHTML = '<div class="small muted">…</div>';
  const ids = simScope === 'title' ? e.id : simScope === 'checked' ? S.checked.join(',') : '';
  try {
    const r = await api('/api/nearest?' + qs({ id: e.id, s: d.section.id, v: d.section.version, i: d.i, ids, k: 12, modality: simMod }));
    if (t !== token) return;
    box.innerHTML = r.hits.map(h => { const e2 = entry(h.entry); return miniHit(h, e2, (simScope === 'title' ? '' : (h.name || '') + (h.text ? ' — ' : '')) + (h.text || '')); }).join('')
      || `<div class="small muted">No other row in the space <code>${esc(r.probe.space)}</code>.</div>`;
  } catch (err) { box.innerHTML = `<div class="small muted">${esc(err.message)}</div>`; }
}

async function show() {
  const t = ++token, { entry: eid, key, row } = S.sel, e = entry(eid), sec = e && sectionOf(e, key);
  if (S.view !== 'explore') return stop();
  if (!e || !sec || row == null) return hint();
  const play = S.autoplay; S.autoplay = false;
  let d;
  try { d = await api(`/api/entry/${eid}/row?` + qs({ s: sec.id, v: sec.version, i: row })); } catch (err) { if (t === token) { stop(); host.innerHTML = `<div class="empty">${esc(err.message)}</div>`; } return; }
  if (t !== token) return;
  stop();
  const s = d.section, sp = d.span, v = d.vector, ver = version(e, s.version);
  const ident = sp && sp.map_a === 1 && sp.map_b === 0 && sp.fps[0] * sp.axis_fps[1] === sp.axis_fps[0] * sp.fps[1];
  const fps = f => `${(f[0] / f[1]).toFixed(3).replace(/\.?0+$/, '')} fps${f[1] !== 1 ? ` (${f[0]}/${f[1]})` : ''}`;
  host.innerHTML = `<div class="insp">
    <div class="insp-head" data-mod="${esc(s.modality)}"><div class="ttl" title="${esc(e.name)}">${modIcon(s.modality)} ${esc(s.id)} <span class="muted">#${d.i} of ${fmtN(d.count)}</span></div>
      <button class="icon-btn" id="i-prev" title="previous row (←)" ${d.i ? '' : 'disabled'}>‹</button><button class="icon-btn" id="i-next" title="next row (→)" ${d.i < d.count - 1 ? '' : 'disabled'}>›</button></div>
    <div id="i-prev-box"></div>
    ${d.text != null ? `<h3>Text</h3><div class="quote">${esc(d.text)}</div>` : ''}
    ${sp ? `<h3>Where it is</h3>${kv([
      ['time', `<b>${fmtT(sp.v0, true)} – ${fmtT(sp.v1, true)}</b> <span class="muted">(${fmtDur(sp.v1 - sp.v0)})</span>`],
      ['frames', `<code>[${fmtN(sp.f0)}, ${fmtN(sp.f1)})</code> <span class="muted">${fmtN(sp.frames)} frame${sp.frames === 1 ? '' : 's'} at ${fps(sp.fps)}</span>`],
      !ident && ['on the axis', `${fmtT(sp.t0, true)} – ${fmtT(sp.t1, true)}`],
      ['axis frames', `<code>[${fmtN(sp.a0)}, ${fmtN(sp.a1)})</code> <span class="muted">at ${fps(sp.axis_fps)}</span>`],
      !ident && ['map', `<code>f_axis = ${sp.map_a} · f + ${sp.map_b}</code>`]])}` : ''}
    <h3>Where it comes from</h3>${kv([
      ['section', `<code>${esc(s.id)}</code> <span class="muted">${s.part} part</span>`], ['role', esc(s.role)], ['modality', s.modality], s.lang && ['language', esc(s.lang)],
      ['key', `<code>${esc(s.space)}/${s.quant}/${s.dim}</code>${s.dim_real && s.dim_real !== s.dim ? ` <span class="muted">(${s.dim_real} real)</span>` : ''}`],
      ['storage', `${esc(s.codec)}${s.shared ? ', shared block' : ''} · ${fmtB(s.bytes)} for ${fmtN(s.count)} rows`],
      ['version', `<code>${s.version.slice(0, 12)}</code>${ver && ver.reference ? ' <span class="badge">reference</span>' : ''}${ver && ver.source.filename ? `<br><span class="muted">${esc(ver.source.filename)}</span>` : ''}`],
      ['revision', s.rev], s.ref && ['ref', `<code>${esc(s.ref)}</code>`],
      ['input', s.prep ? `<code>${s.prep}</code>` : '<span class="muted">no fingerprint</span>']])}
    ${s.prep_object ? `<details style="margin-top:6px"><summary class="small muted">what was fed to the model (the fingerprint's object)</summary><pre class="prep">${esc(JSON.stringify(s.prep_object, null, 1))}</pre></details>` : ''}
    <h3>Vector</h3>
    <canvas class="strip" id="i-strip" style="image-rendering:pixelated"></canvas><div class="small muted" id="i-strip-tip"></div>
    ${kv([['width', `${v.dim} components`], ['norm', v.norm.toFixed(4)], ['range', `${v.min.toFixed(4)} … ${v.max.toFixed(4)} <span class="muted">mean ${v.mean.toFixed(4)}, σ ${v.std.toFixed(4)}</span>`],
      v.scale != null && ['int8 scale', v.scale.toPrecision(5)], ['cosine', `${cosTxt(v.cos_prev)} with the row before, ${cosTxt(v.cos_next)} with the row after`]])}
    ${v.prefix.length > 1 ? `<div class="small muted" style="margin:8px 0 4px">Share of the norm in the first components (Matryoshka widths)</div><div class="pref">${v.prefix.map(p =>
      `<span>${p.dim}</span><div style="height:8px;background:var(--surface-2);border-radius:4px"><i style="display:block;height:100%;width:${(p.norm * 100).toFixed(1)}%;background:var(--accent);border-radius:4px"></i></div><span>${(p.norm * 100).toFixed(1)}%</span>`).join('')}</div>` : ''}
    ${d.overlapping.length ? `<h3>Also at this moment</h3><div id="i-over">${d.overlapping.map(o => miniHit(o, e)).join('')}</div>` : ''}
    <h3>Nearest rows</h3>
    <div class="row" style="gap:6px"><select id="sim-scope"><option value="title">in this title</option>${S.checked.length > 1 ? `<option value="checked">in the ${S.checked.length} ticked titles</option>` : ''}<option value="all">in the whole workspace</option></select>
      <select id="sim-mod"><option value="">any modality</option>${['text', 'image', 'video', 'audio'].map(x => `<option>${x}</option>`).join('')}</select></div>
    <div id="sim-list"></div></div>`;
  preview($('#i-prev-box', host), e, ver, d, play);
  strip($('#i-strip', host), v.values, $('#i-strip-tip', host));
  $('#i-prev', host).onclick = () => select({ row: d.i - 1 });
  $('#i-next', host).onclick = () => select({ row: d.i + 1 });
  const over = $('#i-over', host);
  if (over) over.onclick = ev => { const m = ev.target.closest('.mini'); if (m) select({ entry: e.id, key: m.dataset.k, row: +m.dataset.i }); };
  const sc = $('#sim-scope', host), sm = $('#sim-mod', host);
  if (![...sc.options].some(o => o.value === simScope)) simScope = 'title';
  sc.value = simScope; sm.value = simMod;
  sc.onchange = () => { simScope = sc.value; similar(e, d, token); };
  sm.onchange = () => { simMod = sm.value; similar(e, d, token); };
  $('#sim-list', host).onclick = ev => { const m = ev.target.closest('.mini'); if (m && m.dataset.e) select({ entry: m.dataset.e, key: m.dataset.k, row: +m.dataset.i }); };
  similar(e, d, t);
  if (sp) emit('needle', sp.t0);
}

export function initInspector() {
  host = $('#inspector');
  on('select', show);
  on('route', () => { if (S.view !== 'explore') stop(); });
  on('main-state', playing => { if (playing) stop(); });           // the player started: this pane's own sound stops
  on('media', () => { if (S.view === 'explore') show(); });
  document.addEventListener('keydown', ev => {
    if (S.view !== 'explore' || S.sel.row == null || /INPUT|TEXTAREA|SELECT/.test(ev.target.tagName)) return;
    const sec = sectionOf(entry(S.sel.entry), S.sel.key); if (!sec) return;
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') { if (S.sel.row < sec.count - 1) { select({ row: S.sel.row + 1 }, { replace: true }); ev.preventDefault(); } }
    else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') { if (S.sel.row > 0) { select({ row: S.sel.row - 1 }, { replace: true }); ev.preventDefault(); } }
    else if (ev.key === ' ') { emit('transport', 'toggle'); ev.preventDefault(); }
  });
}
