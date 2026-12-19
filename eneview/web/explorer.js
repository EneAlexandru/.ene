/* eneview - the centre of the Explorer. From the top: the modality legend with the play button, the title's timeline, the
   stage (the title's one video player and, beside it, the cloud of its rows), and under them either the title's sheet
   (versions, sections, packets) or the selected section (its rows as a table or a grid; "Space" gives the stage the room).
   The player and the cloud stay while sections and rows are opened: a row is shown and played in that player, in its own
   version's file. One needle runs through all of it: whatever plays moves it, and the timeline and the cloud follow. */
import { $, api, axisToVersionMs, clip, el, emit, esc, fmtB, fmtN, fmtT, frameUrl, modIcon, modRank, on, toast, versionToAxisMs } from './util.js';
import { S, entry, getCloud, getDetail, getLanes, getRows, playVersion, sectionOf, select, updateEntry, version } from './store.js';
import { Timeline, timelineTools } from './timeline.js';
import { Player } from './player.js';
import { RowsView } from './table.js';
import { SpaceView, parseCloud } from './space.js';
import { addByDialog, browse, locate } from './importer.js';

let host, cur = { entry: null, key: undefined }, token = 0, tl = null, player = null, rows = null, lanes = null, detail = null, space = null, cloud = null, last = null;
const hidden = new Set(JSON.parse(sessionStorage.getItem('eneview-hidden') || '[]'));       // modalities switched off in the legend
let playOnClick = localStorage.getItem('eneview-play-on-click') === '1';                     // a click on a cell or a point also plays it
let secMode = localStorage.getItem('eneview-sec-mode') || '';                                // how a section is shown: '' (by its modality), table, grid, space
const setSecMode = m => { secMode = m; localStorage.setItem('eneview-sec-mode', m); };

const fpsTxt = f => f[0] ? (f[0] / f[1]).toFixed(3).replace(/\.?0+$/, '') : '—';
const mapTxt = v => v.map_a === 1 && v.map_b === 0 ? 'identity' : `${v.map_a} · f + ${v.map_b}`;

function dropRows() { if (rows) { rows.destroy(); rows = null; } }
function teardown() { dropRows(); if (player) { player.destroy(); player = null; } if (space) { space.destroy(); space = null; } }
const playLabel = on => { const b = host && $('#x-play', host); if (b) { b.textContent = on ? '⏸ Pause' : '▶ Play video'; b.classList.toggle('ghost', on); } };

/* the one needle: `ms` on the axis; `playing` when something is being played, so the cloud's focus follows it */
function needle(ms, playing = false) { last = { ms, playing }; if (tl) tl.setNeedle(ms); if (space) space.setNow(ms, playing); }

/* the legend: a chip per modality with its colour, its shape and its number of rows; a press shows or hides it everywhere */
function legend(e) {
  const counts = {};
  for (const s of e.sections) counts[s.modality] = (counts[s.modality] || 0) + s.count;
  const d = el(`<div class="chips"><button class="btn small" id="x-play" title="play or pause the film in the player below (space)">▶ Play video</button>${Object.keys(counts).sort((a, b) => modRank(a) - modRank(b)).map(m => `<button class="chip ${hidden.has(m) ? 'off' : ''}" data-mod="${esc(m)}" aria-pressed="${!hidden.has(m)}" title="show or hide the ${esc(m)} rows, in the timeline and in the cloud"><i></i>${esc(m)}<span class="n">${fmtN(counts[m])}</span></button>`).join('')}
    <span class="spacer" style="flex:1"></span><label class="toggle" title="a click on a cell of the timeline or on a point of the cloud selects the row and plays it; without this, a double click plays"><input type="checkbox" ${playOnClick ? 'checked' : ''}>play on click</label></div>`);
  d.onclick = ev => {
    if (ev.target.closest('#x-play')) { if (player) player.toggle(); return; }
    const b = ev.target.closest('.chip'); if (!b) return;
    const m = b.dataset.mod; if (hidden.has(m)) hidden.delete(m); else hidden.add(m);
    sessionStorage.setItem('eneview-hidden', JSON.stringify([...hidden]));
    b.classList.toggle('off', hidden.has(m)); b.setAttribute('aria-pressed', !hidden.has(m));
    if (tl) tl.setHidden(hidden); if (space) space.setHidden(hidden);
  };
  d.querySelector('input').onchange = ev => { playOnClick = ev.target.checked; localStorage.setItem('eneview-play-on-click', playOnClick ? '1' : '0'); };
  return d;
}

/* the cloud of the title's rows in `box`; a pick in it opens the row */
async function mountSpace(box, e) {
  box.innerHTML = '<div class="empty">placing the rows in space…</div>';
  let c;
  try { c = await getCloud(e.id, parseCloud); } catch (err) { if (box.isConnected) box.innerHTML = `<div class="empty">${esc(err.message)}</div>`; return; }
  if (!box.isConnected || S.sel.entry !== e.id) return;
  cloud = c;
  if (space) space.destroy();
  space = new SpaceView(box, { e, cloud: c, lanes,
    onPick: (key, row) => select({ key, row }, { play: playOnClick }),
    onPlay: (key, row) => select({ key, row }, { play: true }),
    onFocus: (f, near) => { if (tl) tl.setMarks(near); } });
  space.setHidden(hidden); space.setSelection(S.sel.key, S.sel.row);
  if (last) space.setNow(last.ms, last.playing);
}

function empty() {
  teardown(); cur = { entry: null, key: undefined }; tl = null;
  host.classList.remove('fill');
  const none = !S.tree || !S.tree.titles, local = S.status && S.status.local;
  host.innerHTML = none ? `<div class="empty-state"><h1>No <code>.ene</code> files yet</h1>
      <p>Add a folder (every <code>.ene</code> under it is found, and the films next to them), pick files, or drop <code>.ene</code> files and folders anywhere on this page.</p>
      ${local ? '<div class="row"><button class="btn" id="e-folder">Add a folder…</button><button class="btn ghost" id="e-files">Add files…</button><button class="btn ghost" id="e-browse">Browse</button></div>'
      : '<p class="muted">Files are added from the computer the viewer runs on.</p>'}
      <p class="small muted" style="margin-top:14px">From the command line: <code>python -m eneview &lt;folders and files&gt;</code></p></div>`
    : '<div class="empty-state"><h1>Select a title</h1><p>The tree on the left lists every title found. Open one to see its timeline; open a section to see its rows.</p></div>';
  const f = $('#e-folder', host); if (f) { f.onclick = () => addByDialog('folder'); $('#e-files', host).onclick = () => addByDialog('files'); $('#e-browse', host).onclick = () => browse('ene'); }
}

function mediaCell(e, v) {
  const m = v.media || {}, local = S.status.local;
  if (!m.path) return `<span class="badge warn">${esc(m.note || 'no source file')}</span> ${local && (v.timeline || m.wanted) ? `<button class="link" data-loc="${v.id}">Locate…</button>` : ''}`;
  const size = m.size_match === false ? ' <span class="badge warn" title="the description records another size: this may be a different encode">size differs</span>' : '';
  const hash = m.hash_match === true ? ' <span class="badge ok">sha256 matches</span>' : m.hash_match === false ? ' <span class="badge bad">sha256 differs</span>' : '';
  return `<span title="${esc(m.path)}">${esc(m.path.split(/[\\/]/).pop())}</span> <span class="muted">${esc(m.note)} · ${m.mode === 'direct' ? 'played directly' : 'transcoded to play'}</span>${size}${hash}
    ${local ? `<button class="link" data-loc="${v.id}">Change…</button>${v.source_hash ? ` <button class="link" data-ver="${v.id}">Verify</button>` : ''}` : ''}`;
}

function sheet(body, e, d) {
  const src = v => v.source || {};
  body.innerHTML = `<div class="card" style="margin-top:14px"><dl class="kv">
      <dt>file</dt><dd title="${esc(e.path)}">${esc(e.path)}</dd><dt>size</dt><dd>${fmtB(e.bytes)} · ${d.packets.length} packet${d.packets.length === 1 ? '' : 's'} ${e.hash_ok ? '<span class="badge ok">sha256 ok</span>' : '<span class="badge bad">sha256 fails</span>'}</dd>
      <dt>title id</dt><dd><code>${e.title_id}</code></dd>
      ${Object.keys(e.ids || {}).length ? `<dt>known as</dt><dd>${Object.entries(e.ids).map(([k, v]) => `${esc(k)} <code>${esc(v)}</code>`).join(' · ')}</dd>` : ''}
      <dt>axis</dt><dd>${fpsTxt(e.axis_fps)} fps · ${fmtT(e.duration_ms, true)}</dd>
      <dt>content</dt><dd>${e.sections.length} sections · ${fmtN(e.n_rows)} rows · ${e.versions.length} version${e.versions.length === 1 ? '' : 's'}</dd>
      ${Object.entries(d.spaces || {}).map(([k, v]) => `<dt>space</dt><dd><code>${esc(k)}</code> <span class="muted">${esc(v.model || v.name || '')}${v.dim ? ' · ' + v.dim + ' dim' : ''}${v.mrl ? ' · widths ' + v.mrl.join(', ') : ''}</span></dd>`).join('')}
    </dl></div>
    <h2>Versions</h2>
    <div class="card scroll-x" style="padding:6px 10px"><table><thead><tr><th>version</th><th class="r">fps</th><th class="r">frames</th><th class="r">length</th><th>to the axis</th><th>source</th><th>film</th></tr></thead><tbody>
      ${e.versions.map(v => `<tr><td><code>${v.id.slice(0, 12)}</code> ${v.reference ? '<span class="badge">reference</span>' : ''}${v.timeline ? '' : ' <span class="badge">title part only</span>'}</td>
        <td class="r">${fpsTxt(v.fps)}</td><td class="r">${fmtN(v.duration)}</td><td class="r">${v.timeline ? fmtT(v.duration_ms) : ''}</td><td><code>${mapTxt(v)}</code></td>
        <td>${esc(src(v).filename || '')}${src(v).video ? ` <span class="muted">${src(v).video.width}×${src(v).video.height} ${esc(src(v).video.codec || '')}${(src(v).audio || []).length ? ' + ' + src(v).audio.map(a => esc(a.codec)).join(', ') : ''}</span>` : ''}</td>
        <td>${mediaCell(e, v)}</td></tr>`).join('')}</tbody></table></div>
    <h2>Sections</h2>
    <div class="card scroll-x" style="padding:6px 10px"><table id="x-secs"><thead><tr><th>part</th><th>section</th><th>role</th><th>language</th><th class="r">rows</th><th>key</th><th>stored as</th><th>input fingerprint</th><th class="r">bytes</th></tr></thead><tbody>
      ${d.sections.map(s => `<tr class="click" data-k="${esc(s.key)}"><td class="muted">${s.part}</td><td>${modIcon(s.modality)} <b>${esc(s.id)}</b>${e.versions.length > 1 ? ` <span class="muted">@${s.version.slice(0, 6)}</span>` : ''}</td><td>${esc(s.role)}</td><td>${esc(s.lang || '')}</td>
        <td class="r">${fmtN(s.count)}</td><td><code>${esc(s.space)}/${s.quant}/${s.dim}</code></td><td class="muted">${esc(s.codec)}${s.shared ? ' · shared block' : ''}${s.has_text ? ' · text' : ''}</td><td><code>${s.prep || '—'}</code></td><td class="r">${fmtB(s.bytes)}</td></tr>`).join('')}</tbody></table></div>
    <h2>Packets</h2>
    <div class="card scroll-x" style="padding:6px 10px"><table><thead><tr><th class="r">#</th><th class="r">offset</th><th class="r">bytes</th><th class="r">versions</th><th class="r">sections</th><th>description</th><th>layout</th><th>sha256</th></tr></thead><tbody>
      ${d.packets.map(p => `<tr><td class="r">${p.index}</td><td class="r">${fmtN(p.offset)}</td><td class="r">${fmtN(p.length)}</td><td class="r">${p.versions}</td><td class="r">${p.sections}</td><td>${p.description ? 'yes' : '—'}</td>
        <td>${p.one_block ? 'one shared block' : 'a block per section'}</td><td>${p.hash_ok ? '<span class="badge ok">ok</span>' : '<span class="badge bad">fails</span>'}</td></tr>`).join('')}</tbody></table></div>
    <details style="margin-top:14px"><summary class="muted">Description (the JSON the file carries)</summary><pre class="json">${esc(JSON.stringify(d.description, null, 1))}</pre></details>`;
  $('#x-secs', body).onclick = ev => { const tr = ev.target.closest('tr[data-k]'); if (tr) select({ key: tr.dataset.k, row: null }); };
  body.onclick = async ev => {
    const loc = ev.target.closest('[data-loc]'), ver = ev.target.closest('[data-ver]');
    if (loc) locate(e.id, version(e, loc.dataset.loc));
    else if (ver) {
      ver.textContent = 'hashing…'; ver.disabled = true;
      try { const m = await api(`/api/entry/${e.id}/media/verify`, { json: { version: ver.dataset.ver } }); const v = version(e, ver.dataset.ver); v.media = m; if (m.hash_note) toast(m.hash_note); updateEntry(e); }
      catch (err) { toast(err.message); ver.textContent = 'Verify'; ver.disabled = false; }
    }
  };
}

async function sectionView(body, e, sec, t) {
  const ver = version(e, sec.version);
  body.innerHTML = `<div class="sec-bar" data-mod="${esc(sec.modality)}" style="margin-top:12px"><h1>${modIcon(sec.modality)} ${esc(sec.id)}</h1>
      <span class="badge">${sec.part} part</span><span class="badge">${esc(sec.role)}</span>${sec.lang ? `<span class="badge">${esc(sec.lang)}</span>` : ''}<span class="badge">${fmtN(sec.count)} rows</span>
      <span class="badge"><code>${esc(sec.space)}/${sec.quant}/${sec.dim}</code></span>${e.versions.length > 1 ? `<span class="badge">version ${sec.version.slice(0, 6)}</span>` : ''}
      <div class="spacer"></div><input type="search" id="x-filter" placeholder="filter by text" style="display:none;padding:4px 8px;border:1px solid var(--axis);border-radius:6px;background:var(--surface);width:170px">
      <span class="small muted" id="x-count"></span>
      <div class="seg" id="x-mode"><button data-m="table" class="on" title="one line per row">Table</button><button data-m="grid" title="the rows as pictures">Grid</button><button data-m="space" title="no rows: the player and the cloud take the room">Space</button></div>
      <div class="seg" id="x-order"><button data-o="file" class="on" title="the order of the file: by time">In order</button><button data-o="sim" title="nearest to the selected row first">By similarity</button></div></div>
    <div id="x-rows" style="flex:1;min-height:240px;display:flex;flex-direction:column"><div class="empty">loading…</div></div>`;
  let data;
  try { data = await getRows(e.id, sec); } catch (err) { $('#x-rows', body).innerHTML = `<div class="empty">${esc(err.message)}</div>`; return; }
  if (t !== token) return;
  const rh = $('#x-rows', body);
  rows = new RowsView(rh, { e, sec, ver, data, onPick: i => select({ row: i }), onPlay: i => select({ row: i }, { play: true }) });
  rh.firstElementChild.style.flex = '1'; rh.firstElementChild.style.minHeight = '0';
  const mode = $('#x-mode', body), order = $('#x-order', body), filter = $('#x-filter', body);
  mode.querySelector('[data-m=grid]').disabled = !rows.canGrid;
  const show = m => {                                  // table or grid under a compact stage, or no rows and a stage that takes the room
    if (m === 'grid' && !rows.canGrid) m = 'table';
    const sp = m === 'space';
    rh.style.display = sp ? 'none' : 'flex';
    for (const x of [order, filter]) x.style.visibility = sp ? 'hidden' : '';
    stageSize(sp ? 'big' : 'compact');
    if (!sp) { rows.setMode(m); if (S.sel.row != null) rows.select(S.sel.row); }
    mode.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.m === m));
  };
  show(secMode || (sec.modality === 'image' ? 'grid' : 'table'));
  mode.onclick = ev => { const b = ev.target.closest('button'); if (!b || b.disabled) return; setSecMode(b.dataset.m); show(b.dataset.m); };
  order.onclick = async ev => {
    const b = ev.target.closest('button'); if (!b) return;
    if (b.dataset.o === 'sim' && S.sel.row == null) return toast('Select a row first: the others are ordered by their cosine with it');
    await rows.sortBySimilarity(b.dataset.o === 'sim' ? S.sel.row : null);
    order.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    if (S.sel.row != null) rows.select(S.sel.row, b.dataset.o !== 'sim');
  };
  if (data.text) { filter.style.display = ''; filter.oninput = () => { const n = rows.setFilter(filter.value); $('#x-count', body).textContent = filter.value ? `${fmtN(n)} of ${fmtN(sec.count)}` : ''; }; }
  rows.select(S.sel.row);
}

async function render() {
  if (S.view !== 'explore') return teardown();
  const t = ++token, { entry: eid, key, row } = S.sel, e = entry(eid);
  if (!e) return empty();
  if (eid !== cur.entry) {
    teardown(); cur = { entry: null, key: undefined }; cloud = null; last = null;
    try { [detail, lanes] = await Promise.all([getDetail(eid), getLanes(eid)]); } catch (err) { if (t === token) host.innerHTML = `<div class="empty">${esc(err.message)}</div>`; return; }
    if (t !== token) return;
    host.innerHTML = `<div class="sheet-head"><div><h1 id="x-title" style="cursor:pointer" title="the title's sheet">${esc(e.name)}${e.year ? ` <span class="muted" style="font-weight:400">(${e.year})</span>` : ''}</h1>
        <div class="small muted">${esc(e.kind || '')}${e.kind ? ' · ' : ''}${esc(e.file)} · ${fmtT(e.duration_ms)} · ${fmtN(e.n_rows)} rows in ${e.sections.length} sections</div></div></div>
      <div class="card" id="x-tl-card" style="padding:10px 12px"></div>
      <div class="stage" id="x-stage"><div id="x-player"></div><div class="card space-card" id="x-space"></div></div>
      <div id="x-body"></div>`;
    $('#x-title', host).onclick = () => select({ key: null, row: null });
    const card = $('#x-tl-card', host);
    card.append(legend(e));
    if (lanes.lanes.length) {
      const th = el('<div></div>');
      tl = new Timeline(th);
      tl.onPick = (lane, i) => select({ key: lane.key, row: i }, { play: playOnClick });
      tl.onPlay = (lane, i) => select({ key: lane.key, row: i }, { play: true });
      tl.onLane = lane => select({ key: lane.key, row: null });
      tl.tipFn = (l, i) => {                           // the row's text when the file stores one, and the picture it starts on
        const ver = version(e, l.version), m = ver && ver.media, sec = cloud && cloud.byKey[l.key], text = sec && sec.labels && sec.labels[i];
        return (text ? `<div>${esc(clip(text, 200))}</div>` : '') + (l.f0 && m && m.path && m.has_video ? `<img data-src="${frameUrl(e.id, ver.id, l.f0[i], 240)}" alt="">` : '');
      };
      tl.onSeek = ms => {
        const sec = sectionOf(e, S.sel.key), lane = sec && lanes.lanes.find(l => l.key === sec.key);
        if (lane && lane.t0.length) { let k = tl._first(tl.lanes.find(l => l.key === lane.key), ms); select({ row: k }); }
        else if (player) player.seek(axisToVersionMs(ms, player.ver, e.axis_fps), player.playing);
      };
      card.append(timelineTools(tl), th);
      tl.hidden = new Set(hidden);
      tl.setLanes(lanes.lanes.map(l => ({ ...l, label: e.versions.length > 1 ? `${l.id} @${l.version.slice(0, 4)}` : l.id })), lanes.duration_ms);
    } else { tl = null; card.append(el('<div class="small muted" style="margin-top:8px">This title has no timeline part: its vectors describe the title as a whole.</div>')); }
    player = new Player($('#x-player', host), { onLocate: (id, v) => locate(id, v), onState: on => { playLabel(on); emit('main-state', on); },
      onTime: ms => needle(versionToAxisMs(ms, player.ver, e.axis_fps), player.playing) });
    player.setSource(e.id, playVersion(e) || e.versions.find(v => v.timeline) || e.versions[0]);
    mountSpace($('#x-space', host), e);
    cur.entry = eid;
  }
  if (key !== cur.key) {
    dropRows();
    cur.key = key;
    const body = $('#x-body', host), sec = sectionOf(e, key);
    host.classList.toggle('fill', !!sec);
    if (!sec) stageSize('');
    if (sec) await sectionView(body, e, detail.sections.find(s => s.key === key) || sec, t); else sheet(body, e, detail);
    if (t !== token) return;
  }
  if (tl) { tl.setSel(key && row != null ? key : null, row); if (key && row != null) { const lane = tl.lanes.find(l => l.key === key); if (lane && lane.t0[row] != null) tl.reveal(lane.t0[row]); } tl.draw(); }
  if (rows) rows.select(row);
  if (space) space.setSelection(key, row);
  if (row == null && player && player.video && player.lo != null) player.setRange(null, null);      // no row: the player is the whole film's again
}

/* how much room the stage takes: '' on the title's sheet, 'compact' above a section's rows, 'big' in their place */
function stageSize(size) { const st = host && $('#x-stage', host); if (!st) return; st.classList.toggle('compact', size === 'compact'); st.classList.toggle('big', size === 'big'); if (space) space.req(); }

/* a row asks to be shown: the player goes to its version's file and to its span, and plays it when asked */
function cue({ version: vid, lo, hi, play }) {
  const e = entry(S.sel.entry), ver = e && version(e, vid);
  if (!player || !ver || S.view !== 'explore') return;
  if (!player.ver || player.ver.id !== ver.id) player.setSource(e.id, ver);
  if (!player.video) return;                              // no source file for this version: the player says so
  if (hi == null) { player.setRange(null, null); player.seek(lo, play); } else player.playRange(lo, hi, play);
}

export function initExplorer() {
  host = $('#view-explore');
  on('select', render);
  on('workspace', () => { cur = { entry: null, key: undefined }; });
  on('media', id => { if (id === S.sel.entry) { cur = { entry: null, key: undefined }; render(); } });
  on('needle', (ms, playing) => { if (S.view === 'explore') needle(ms, playing); });
  on('cue', cue);
  on('transport', what => { if (!player || S.view !== 'explore') return; if (what === 'pause') player.pause(); else if (what === 'play') player.play(); else player.toggle(); });
  on('route', () => { if (S.view !== 'explore') teardown(); else if (!player && !rows) cur = { entry: null, key: undefined }; });
}
