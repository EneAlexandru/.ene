/* eneview - comparing the ticked titles (two to four).
   Side by side: a player and a timeline per title, linked on the axis clock. One probe colours every lane and fills a list of
   hits per title: either a row (click a cell: its nearest rows in every title) or a query (after the model was loaded).
   Matrix: the cosine of every row of one section against every row of another. Structure: what each file holds, and how
   the sections of the others relate to those of the first. */
import { $, api, axisToVersionMs, el, esc, fmtDur, fmtN, fmtT, frameUrl, modIcon, on, qs, seqRGB, toast, versionToAxisMs } from './util.js';
import { S, entry, getLanes, go, loadModel, playVersion, select, toggleChecked, version } from './store.js';
import { Timeline, timelineTools } from './timeline.js';
import { Player } from './player.js';

let host, token = 0, cols = [], linked = true, K = 5, probeLabel = '';
const mx = { a: null, as: null, b: null, bs: null, dim: '' };

function teardown() { for (const c of cols) c.player.destroy(); cols = []; }
const others = () => S.checked.map(entry).filter(Boolean);

/* ------------------------------------------------------------------ side by side, neighbours, query */
function seekCol(c, axisMs, spread) {
  if (c.player.video) c.player.seek(axisToVersionMs(axisMs, c.ver, c.e.axis_fps), c.player.playing);
  c.tl.setNeedle(axisMs);
  if (spread && linked) for (const o of cols) if (o !== c) seekCol(o, axisMs, false);
}

function hitsHtml(c, sections, space) {
  // the probe's own section first, then by how far the best row stands out; one-row sections (no spread to stand out from) last
  const rank = s => [s.top.some(h => h.self) ? 0 : 1, s.count > 1 ? 0 : 1, -s.top[0].z];
  const secs = sections.filter(s => s.top.length).sort((a, b) => { const x = rank(a), y = rank(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; });
  if (!secs.length) return `<div class="small muted" style="padding:8px 0">No section of this title lives in the space <code>${esc(space || '?')}</code>: its vectors cannot be compared with the probe.</div>`;
  return secs.map(s => {
    const ver = version(c.e, s.version), thumb = ver && ver.media && ver.media.path && ver.media.has_video;
    return `<h4><span>${modIcon(s.modality)} ${esc(s.id)}</span><span class="muted" title="mean ${s.mean.toFixed(3)}, σ ${s.std.toFixed(3)} over ${s.count} rows">${fmtN(s.count)} rows</span></h4>` + s.top.map((h, r) =>
      `<div class="mini ${thumb && h.span ? '' : 'nothumb'}" data-k="${esc(s.key)}" data-i="${h.i}" ${h.span ? `data-t0="${h.span.t0}" data-t1="${h.span.t1}"` : ''}>
        ${thumb && h.span ? `<img loading="lazy" src="${frameUrl(c.e.id, ver.id, h.span.f0, 160)}" alt="">` : ''}
        <div style="min-width:0"><div class="l1"><span class="muted">${r + 1}.</span><b>${h.score.toFixed(3)}</b><span class="muted" title="standard deviations above the section's mean">z ${h.z.toFixed(1)}</span>
          ${h.span ? `<span>${fmtT(h.span.t0)}</span>` : ''}${h.self ? '<span class="badge">the probe</span>' : ''}<span class="spacer" style="flex:1"></span><button class="link" data-open title="open this row in the Explorer">↗</button></div>
        <div class="l2">${esc(h.text || '')}</div></div></div>`).join('');
  }).join('');
}

function applyResult(entries, space) {
  for (const c of cols) {
    const r = entries.find(x => x.entry === c.e.id), map = {};
    for (const s of r ? r.sections : []) if (s.scores) map[s.key] = { v: s.scores, min: s.min, max: s.max, top: s.top.map(h => h.i) };
    c.tl.setScores(map);
    c.hits.innerHTML = hitsHtml(c, r ? r.sections : [], space);
  }
}

function clearProbe() {
  probeLabel = '';
  for (const c of cols) { c.tl.setScores(null); c.tl.setSel(null); c.hits.innerHTML = ''; }
  const p = $('#c-probe', host); if (p) p.innerHTML = '<span class="muted">Click a cell of any timeline: its nearest rows are found in every title, and every lane is coloured by its cosine with it.</span>';
}

async function probeRow(c, lane, i) {
  const t = ++token;
  for (const o of cols) o.tl.setSel(o === c ? lane.key : null, i);
  seekCol(c, lane.t0[i], true);
  try {
    const r = await api('/api/similar?' + qs({ id: c.e.id, s: lane.id, v: lane.version, i, ids: S.checked.join(','), k: K, full: true }));
    if (t !== token) return;
    probeLabel = `Row probe: <b>${esc(c.e.name)}</b> · ${modIcon(lane.modality)} ${esc(lane.id)} #${i} · ${fmtT(lane.t0[i], true)}${lane.t1[i] - lane.t0[i] > 100 ? ' (' + fmtDur(lane.t1[i] - lane.t0[i]) + ')' : ''}`;
    $('#c-probe', host).innerHTML = probeLabel + ' <button class="link" id="c-clear">clear</button>';
    $('#c-clear', host).onclick = clearProbe;
    applyResult(r.entries, r.probe.space);
  } catch (err) { toast(err.message); }
}

function queryBox() {
  const st = S.status.model, box = $('#c-query', host); if (!box) return;
  if (st.state !== 'loaded') {
    box.innerHTML = `<span class="small muted">A text, picture or sound query needs the embedding model (it takes GPU memory, so it is never loaded unasked).</span>
      <button class="btn ghost small" id="c-load" ${st.state === 'loading' ? 'disabled' : ''}>${st.state === 'loading' ? 'Loading the model…' : 'Load the model'}</button>${st.state === 'error' ? `<span class="small" style="color:var(--critical)">${esc(st.error || '')}</span>` : ''}`;
    $('#c-load', box).onclick = loadModel;
    return;
  }
  if (box.dataset.ready) return;
  box.dataset.ready = '1';
  box.innerHTML = `<form class="qbox" style="flex:1;margin:0"><input type="text" name="q" placeholder="the same query on every ticked title" autocomplete="off">
    <label class="file-chip">picture<input type="file" name="image" accept="image/*" hidden><span class="x" hidden>✕</span></label>
    <label class="file-chip">sound<input type="file" name="audio" accept="audio/*" hidden><span class="x" hidden>✕</span></label>
    <select name="dim" title="Matryoshka width">${(st.widths || [st.dim]).map(w => `<option value="${w}">${w}</option>`).join('')}</select><button class="btn">Search</button></form>`;
  const form = box.querySelector('form');
  form.querySelectorAll('.file-chip').forEach(chip => {
    const inp = chip.querySelector('input'), x = chip.querySelector('.x');
    inp.onchange = () => { chip.classList.toggle('has', !!inp.files.length); x.hidden = !inp.files.length; };
    x.onclick = ev => { ev.preventDefault(); inp.value = ''; inp.onchange(); };
  });
  form.onsubmit = async ev => {
    ev.preventDefault();
    const fd = new FormData(form), t = ++token, q = (fd.get('q') || '').trim();
    for (const k of ['image', 'audio']) if (!fd.get(k) || !fd.get(k).size) fd.delete(k);
    if (!q && !fd.has('image') && !fd.has('audio')) return toast('Type a query, or attach a picture or a sound');
    fd.set('ids', S.checked.join(',')); fd.set('k', K);
    const btn = form.querySelector('button.btn'); btn.disabled = true;
    try {
      const r = await api('/api/search', { method: 'POST', body: fd });
      if (t !== token) return;
      for (const c of cols) c.tl.setSel(null);
      probeLabel = `Query: ${q ? '“' + esc(q) + '”' : ''}${fd.has('image') ? ' + picture' : ''}${fd.has('audio') ? ' + sound' : ''} <span class="muted">· ${r.query.dim} components${r.query.embed_ms != null ? ' · embedded in ' + Math.round(r.query.embed_ms) + ' ms' : ''}</span>`;
      $('#c-probe', host).innerHTML = probeLabel + ' <button class="link" id="c-clear">clear</button>';
      $('#c-clear', host).onclick = clearProbe;
      applyResult(r.entries, r.query.space);
    } catch (err) { toast(err.message); } finally { btn.disabled = false; }
  };
}

async function side(body, es) {
  const t = ++token, same = new Set(es.map(e => e.title_id)).size === 1;
  body.innerHTML = `<div class="card" style="padding:10px 12px;margin-bottom:12px">
      <div class="cmp-tools" style="margin-bottom:8px"><label title="a seek in one title moves the others to the same time on the axis"><input type="checkbox" id="c-link" ${linked ? 'checked' : ''}> link time</label>
        <button class="btn ghost small" id="c-play">▶ all</button><button class="btn ghost small" id="c-pause">⏸ all</button>
        <span class="small muted">${same ? 'The same title in every file: their versions share one axis.' : 'Different titles: linked time is the same position from the start.'}</span>
        <span class="spacer" style="flex:1"></span><label>rows per section <select id="c-k">${[3, 5, 8, 12].map(k => `<option ${k === K ? 'selected' : ''}>${k}</option>`).join('')}</select></label></div>
      <div class="row" id="c-query" style="margin-bottom:8px"></div>
      <div class="probe" id="c-probe"></div>
      <div class="legend"><span>cosine, low</span><span class="ramp"></span><span>high — each lane on its own scale; outlined cells are its top rows</span></div></div>
    <div class="cmp-cols" style="grid-template-columns:repeat(${es.length}, minmax(0, 1fr))"></div>`;
  const grid = body.querySelector('.cmp-cols');
  for (const e of es) {
    const ver = playVersion(e) || e.versions.find(v => v.timeline) || e.versions[0];
    const box = el(`<div class="cmp-col card" style="padding:10px 12px"><div class="hd"><b title="${esc(e.path)}">${esc(e.name)}</b><span class="small muted" title="${esc(e.file)}">${esc(e.file)}</span>
      <button class="link" data-open title="open in the Explorer">↗</button><button class="link" data-drop title="take out of the comparison">✕</button></div><div class="c-p"></div><div class="c-t"></div><div class="hits"></div></div>`);
    grid.appendChild(box);
    const c = { e, ver, hits: box.querySelector('.hits') };
    c.player = new Player(box.querySelector('.c-p'), { small: true, onTime: ms => c.tl && c.tl.setNeedle(versionToAxisMs(ms, ver, e.axis_fps)),
      onUserSeek: ms => { if (linked) for (const o of cols) if (o !== c) seekCol(o, versionToAxisMs(ms, ver, e.axis_fps), false); } });
    c.player.setSource(e.id, ver);
    const th = el('<div></div>');
    c.tl = new Timeline(th, { labelWidth: 104, onPick: (lane, i) => probeRow(c, lane, i), onSeek: ms => seekCol(c, ms, true) });
    box.querySelector('.c-t').append(timelineTools(c.tl), th);
    box.querySelector('[data-open]').onclick = () => select({ entry: e.id, key: null, row: null });
    box.querySelector('[data-drop]').onclick = () => toggleChecked(e.id, false);
    c.hits.onclick = ev => {
      const m = ev.target.closest('.mini'); if (!m) return;
      if (ev.target.closest('[data-open]')) return select({ entry: e.id, key: m.dataset.k, row: +m.dataset.i });
      if (m.dataset.t0 == null) return select({ entry: e.id, key: m.dataset.k, row: +m.dataset.i });
      const t0 = +m.dataset.t0, t1 = +m.dataset.t1;
      c.tl.reveal(t0); c.tl.setNeedle(t0);
      if (c.player.video) c.player.playRange(axisToVersionMs(t0, ver, e.axis_fps), axisToVersionMs(t1, ver, e.axis_fps), true);
    };
    cols.push(c);
  }
  $('#c-link', body).onchange = ev => { linked = ev.target.checked; };
  $('#c-play', body).onclick = () => cols.forEach(c => c.player.play());
  $('#c-pause', body).onclick = () => cols.forEach(c => c.player.pause());
  $('#c-k', body).onchange = ev => { K = +ev.target.value; };
  clearProbe(); queryBox();
  const all = await Promise.all(cols.map(c => getLanes(c.e.id).catch(() => ({ lanes: [], duration_ms: 0 }))));
  if (t !== token) return;
  cols.forEach((c, n) => c.tl.setLanes(all[n].lanes, all[n].duration_ms));
}

/* ------------------------------------------------------------------ matrix */
async function matrix(body, es) {
  const t = ++token;
  const secsOf = e => e.sections.filter(s => s.count > 1);
  if (!es.includes(entry(mx.a))) { mx.a = es[0].id; mx.as = null; }
  if (!es.includes(entry(mx.b))) { mx.b = es[1].id; mx.bs = null; }
  const ea = entry(mx.a), eb = entry(mx.b);
  const sa = secsOf(ea).find(s => s.key === mx.as) || secsOf(ea).find(s => s.part === 'timeline') || secsOf(ea)[0];
  if (!sa) { body.innerHTML = '<div class="empty">The first title has no section with more than one row.</div>'; return; }
  mx.as = sa.key;
  const okB = secsOf(eb).filter(s => s.space === sa.space);
  const sb = okB.find(s => s.key === mx.bs) || okB.find(s => s.id === sa.id) || okB[0];
  mx.bs = sb ? sb.key : null;
  const opt = (list, cur, f) => list.map(x => `<option value="${esc(x[0])}" ${x[0] === cur ? 'selected' : ''}>${esc(x[1])}</option>`).join('');
  const secLabel = s => `${s.id} (${s.modality}, ${s.count} rows)`;
  body.innerHTML = `<div class="card"><div class="mx-tools"><span>rows ↓</span><select id="m-a">${opt(es.map(e => [e.id, e.name + ' — ' + e.file]), mx.a)}</select><select id="m-as">${opt(secsOf(ea).map(s => [s.key, secLabel(s)]), mx.as)}</select>
      <span style="margin-left:10px">columns →</span><select id="m-b">${opt(es.map(e => [e.id, e.name + ' — ' + e.file]), mx.b)}</select><select id="m-bs">${opt(okB.map(s => [s.key, secLabel(s)]), mx.bs)}</select>
      <span style="margin-left:10px">width</span><select id="m-dim">${opt([['', 'full'], ...[512, 256, 128].filter(w => w < sa.dim).map(w => [String(w), String(w)])], mx.dim)}</select></div>
    <div class="small muted" id="m-info">Every row of one section against every row of the other. Two versions of the same content draw a diagonal; its slope and offset are their alignment.</div>
    <div class="mx-wrap tl-wrap"><canvas></canvas><div class="tip"></div></div>
    <div class="legend"><span id="m-lo"></span><span class="ramp"></span><span id="m-hi"></span><span>cosine</span></div>
    <div class="grid2" id="m-pick" style="margin-top:10px"></div></div>`;
  for (const [id, k] of [['m-a', 'a'], ['m-as', 'as'], ['m-b', 'b'], ['m-bs', 'bs'], ['m-dim', 'dim']]) $('#' + id, body).onchange = ev => { mx[k] = ev.target.value; if (k === 'a') mx.as = null; if (k !== 'bs' && k !== 'dim') mx.bs = null; matrix(body, es); };      // the other side follows to the section of the same name
  if (!sb) { $('#m-info', body).textContent = `No section of the second title lives in the space ${sa.space}: their vectors cannot be compared.`; return; }
  let r, la, lb;
  try {
    [r, la, lb] = await Promise.all([fetch('/api/matrix?' + qs({ a: ea.id, asec: sa.id, av: sa.version, b: eb.id, bsec: sb.id, bv: sb.version, dim: mx.dim })), getLanes(ea.id), getLanes(eb.id)]);
    if (!r.ok) throw new Error((await r.json()).detail);
  } catch (err) { $('#m-info', body).textContent = err.message; return; }
  const buf = new Float32Array(await r.arrayBuffer());
  if (t !== token) return;
  const [rows, colsN] = r.headers.get('x-shape').split('x').map(Number), [stepA, stepB] = r.headers.get('x-step').split('x').map(Number), [lo, hi] = r.headers.get('x-range').split(',').map(Number);
  const laneA = la.lanes.find(l => l.key === sa.key), laneB = lb.lanes.find(l => l.key === sb.key);
  const canvas = body.querySelector('canvas'), tip = body.querySelector('.tip'), wrap = body.querySelector('.mx-wrap');
  const px = Math.max(1, Math.min(14, Math.floor(Math.min(1100 / colsN, 680 / rows))));
  canvas.width = colsN; canvas.height = rows; canvas.style.width = colsN * px + 'px'; canvas.style.height = rows * px + 'px';
  const g = canvas.getContext('2d'), im = g.createImageData(colsN, rows), rng = Math.max(hi - lo, 1e-6);
  for (let k = 0; k < buf.length; k++) { const c = seqRGB((buf[k] - lo) / rng); im.data[k * 4] = c[0]; im.data[k * 4 + 1] = c[1]; im.data[k * 4 + 2] = c[2]; im.data[k * 4 + 3] = 255; }
  g.putImageData(im, 0, 0);
  $('#m-lo', body).textContent = lo.toFixed(3); $('#m-hi', body).textContent = hi.toFixed(3);
  if (stepA > 1 || stepB > 1) $('#m-info', body).textContent += ` Pooled: a cell is the best of ${stepA} × ${stepB} rows.`;
  const at = ev => { const b = canvas.getBoundingClientRect(); return [Math.max(0, Math.min(rows - 1, Math.floor((ev.clientY - b.top) / b.height * rows))), Math.max(0, Math.min(colsN - 1, Math.floor((ev.clientX - b.left) / b.width * colsN)))]; };
  const when = (lane, i) => lane && lane.t0[i] != null ? ' · ' + fmtT(lane.t0[i], true) : '';
  canvas.onmousemove = ev => {
    const [y, x] = at(ev), i = y * stepA, j = x * stepB, w = wrap.getBoundingClientRect();
    tip.innerHTML = `↓ #${i}${when(laneA, i)}<br>→ #${j}${when(laneB, j)}<br>cosine <b>${buf[y * colsN + x].toFixed(4)}</b>`;
    tip.style.display = 'block'; tip.style.left = Math.min(ev.clientX - w.left + wrap.scrollLeft + 14, wrap.scrollLeft + w.width - 200) + 'px'; tip.style.top = (ev.clientY - w.top + wrap.scrollTop + 16) + 'px';
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; };
  canvas.onclick = ev => {
    const [y, x] = at(ev), cell = (e, s, lane, i, arrow) => {
      const ver = version(e, s.version), ok = lane && ver && ver.media && ver.media.path && ver.media.has_video;
      return `<div>${ok ? `<img style="height:220px;max-width:100%;border-radius:var(--radius);object-fit:contain;background:var(--surface-2);display:block" src="/media/${e.id}/${ver.id}/frame?ms=${Math.round(axisToVersionMs(lane.t0[i], ver, e.axis_fps))}&w=640" alt="">` : ''}
        <div class="small" style="margin-top:4px">${arrow} <b>${esc(e.name)}</b> · ${esc(s.id)} #${i}${when(lane, i)} <button class="link" data-e="${e.id}" data-k="${esc(s.key)}" data-i="${i}">open ↗</button></div></div>`;
    };
    const pick = $('#m-pick', body);
    pick.innerHTML = cell(ea, sa, laneA, y * stepA, '↓') + cell(eb, sb, laneB, x * stepB, '→');
    pick.onclick = e2 => { const b = e2.target.closest('button[data-e]'); if (b) select({ entry: b.dataset.e, key: b.dataset.k, row: +b.dataset.i }); };
  };
}

/* ------------------------------------------------------------------ structure */
const REL = {
  'duplicate': ['duplicate', 'the same key, version and input fingerprint on the same segments (or texts): a merge keeps one of them'],
  'same-source': ['same rows, stored differently', 'the same version, input fingerprint and segments under another key (quantization or width): what a rewrite produces'],
  'variant': ['variant', 'another version, another input or other segments, or rows of the title part without text (never duplicates, by the format\'s rule): both are kept'],
  'other-space': ['another space', 'vectors of another model: not comparable'],
};
async function structure(body, es) {
  const t = ++token;
  body.innerHTML = '<div class="empty">comparing…</div>';
  let d;
  try { d = await api('/api/diff?ids=' + es.map(e => e.id).join(',')); } catch (err) { body.innerHTML = `<div class="empty">${esc(err.message)}</div>`; return; }
  if (t !== token) return;
  const name = id => { const e = entry(id); return e ? `${esc(e.name)}<br><span class="muted" style="font-weight:400">${esc(e.file)}</span>` : id; };
  const heads = d.entries.map(id => `<th class="ent">${name(id)}</th>`).join('');
  const fps = f => f[0] ? (f[0] / f[1]).toFixed(3).replace(/\.?0+$/, '') : '—';
  const line = (label, f) => `<tr><td class="muted">${label}</td>${d.titles.map(x => `<td>${f(x)}</td>`).join('')}</tr>`;
  const verCell = p => p ? `${fps(p.fps)} fps · ${fmtN(p.duration)} frames · <code>${p.map_a === 1 && p.map_b === 0 ? 'identity' : p.map_a + '·f + ' + p.map_b}</code> · rev ${p.rev}${p.reference ? ' <span class="badge">reference</span>' : ''}` : '—';
  const secCell = cell => cell.length ? cell.map(s => `<div><code>${s.quant}/${s.dim}</code> · ${fmtN(s.count)} rows · <code title="input fingerprint">${s.prep ? s.prep.slice(0, 8) : 'no prep'}</code>${cell.length > 1 ? ` <span class="muted">@${s.version.slice(0, 6)}</span>` : ''}</div>`).join('') : '—';
  const why = s => [!s.everywhere && 'not in every file', !s.same_key && 'key differs', !s.same_prep && 'input differs', !s.same_count && 'row count differs'].filter(Boolean).join(', ');
  const cos = v => v == null ? '—' : v.toFixed(4);
  body.innerHTML = `<div class="card" style="margin-bottom:12px"><b>${d.same_title ? 'The same title in every file' : 'Different titles'}</b>
      <span class="muted">${d.same_title ? '— versions and sections are compared record by record; rows are paired by segment (timeline) or by text (title part).' : '— sections are paired by name; rows are paired by segment on the axis, which only says the two were cut the same way.'}</span></div>
    <div class="card scroll-x" style="padding:6px 10px"><table class="diff"><thead><tr><th></th>${heads}</tr></thead><tbody>
      ${line('title id', x => `<code>${x.title_id.slice(0, 16)}</code>`)}${line('axis', x => fps(x.axis_fps) + ' fps · ' + fmtT(x.duration_ms))}${line('versions', x => x.versions)}${line('sections', x => x.sections)}${line('rows', x => fmtN(x.rows))}</tbody></table></div>
    <h2>Versions</h2><div class="card scroll-x" style="padding:6px 10px"><table class="diff"><thead><tr><th>version</th>${heads}<th></th></tr></thead><tbody>
      ${d.versions.map(v => `<tr><td><code>${v.id.slice(0, 12)}</code></td>${v.per.map(p => `<td class="${p ? (v.same ? '' : 'differs') : 'miss'}">${verCell(p)}</td>`).join('')}<td class="muted">${v.everywhere ? (v.same ? 'identical' : 'record differs') : 'not in every file'}</td></tr>`).join('')}</tbody></table></div>
    <h2>Sections</h2><div class="card scroll-x" style="padding:6px 10px"><table class="diff"><thead><tr><th>part</th><th>section</th><th>role</th>${heads}<th></th></tr></thead><tbody>
      ${d.sections.map(s => `<tr><td class="muted">${s.part}</td><td>${modIcon(s.modality)} <b>${esc(s.id)}</b>${s.lang ? ` <span class="muted">${esc(s.lang)}</span>` : ''}</td><td>${esc(s.role)}</td>
        ${s.per.map(c => `<td class="${c.length ? (why(s) && s.everywhere ? 'differs' : '') : 'miss'}">${secCell(c)}</td>`).join('')}<td class="muted">${why(s) || 'identical records'}</td></tr>`).join('')}</tbody></table></div>
    <h2>Rows of the first file against the others</h2><div class="card scroll-x" style="padding:6px 10px"><table class="diff"><thead><tr><th>section</th>${d.entries.length > 2 ? '<th>against</th>' : ''}<th>relation</th><th class="r">paired</th><th>by</th><th class="r">only in the first</th><th class="r">only in the other</th><th class="r">cosine min</th><th class="r">median</th><th class="r">mean</th></tr></thead><tbody>
      ${d.pairs.map(p => `<tr><td>${modIcon(p.modality)} ${esc(p.id)}</td>${d.entries.length > 2 ? `<td>${esc((entry(p.entry_b) || {}).file || p.entry_b)}</td>` : ''}<td><span class="rel ${p.relation}" title="${esc(REL[p.relation][1])}">${REL[p.relation][0]}</span></td>
        <td class="r">${fmtN(p.matched)}</td><td class="muted">${p.match || '—'}</td><td class="r">${fmtN(p.only_a)}</td><td class="r">${fmtN(p.only_b)}</td><td class="r">${cos(p.cos_min)}</td><td class="r">${cos(p.cos_median)}</td><td class="r">${cos(p.cos_mean)}</td></tr>`).join('') || '<tr><td colspan="10" class="muted">No section of the first file has a namesake in the others.</td></tr>'}</tbody></table>
      <div class="small muted" style="padding:8px 2px">${Object.values(REL).map(r => `<b>${r[0]}</b>: ${r[1]}`).join(' · ')}</div></div>`;
}

/* ------------------------------------------------------------------ the view */
function render() {
  teardown(); ++token;
  if (S.view !== 'compare') return;
  const es = others();
  if (es.length < 2) {
    host.innerHTML = `<div class="empty-state"><h1>Tick two to four titles</h1><p>The boxes in the tree on the left choose what is compared: files of the same title (two versions, two builds, a rewrite) or different titles.${es.length ? ` One is ticked: <b>${esc(es[0].name)}</b>.` : ''}</p></div>`;
    return;
  }
  const tabs = [['side', 'Side by side'], ['matrix', 'Similarity matrix'], ['structure', 'Structure']];
  host.innerHTML = `<div class="cmp-tools"><div class="seg">${tabs.map(([k, l]) => `<button data-t="${k}" class="${S.tab === k ? 'on' : ''}">${l}</button>`).join('')}</div>
    <span class="small muted">${es.length} titles: ${es.map(e => esc(e.name)).join(' · ')}</span></div><div id="c-body"></div>`;
  host.querySelector('.seg').onclick = ev => { const b = ev.target.closest('button'); if (b) go('#/compare?tab=' + b.dataset.t); };
  const body = $('#c-body', host);
  if (S.tab === 'matrix') matrix(body, es); else if (S.tab === 'structure') structure(body, es); else side(body, es);
}

export function initCompare() {
  host = $('#view-compare');
  on('compare', render);
  on('checked', () => { $('#cmp-count').textContent = S.checked.length || ''; if (S.view === 'compare') render(); });
  on('route', () => { if (S.view !== 'compare') teardown(); });
  on('status', () => { if (S.view === 'compare' && S.tab === 'side') { const b = $('#c-query', host); if (b && S.status.model.state !== 'loaded') delete b.dataset.ready; queryBox(); } });
  on('media', () => { if (S.view === 'compare') render(); });
}
