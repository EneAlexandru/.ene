/* eneview - what the panes share: the workspace, the selection (kept in the address, so Back works and a view can be
   bookmarked), the titles ticked for comparison, and small caches of what the server computed. */
import { api, emit, qs, toast } from './util.js';

export const S = {
  status: null,
  tree: null,
  entries: new Map(),                 // id -> summary (versions with media, slim sections)
  view: 'explore',
  sel: { entry: null, key: null, row: null },
  autoplay: false,                    // the next row shown in the inspector starts playing (the row's play button)
  checked: JSON.parse(localStorage.getItem('eneview-checked') || '[]'),
  tab: 'side',
};
export const MAX_COMPARE = 4;
const details = new Map(), lanes = new Map(), rowsCache = new Map(), clouds = new Map();

export async function loadStatus() { S.status = await api('/api/status'); emit('status'); return S.status; }

export function setTree(tree) {
  S.tree = tree; S.entries.clear(); details.clear(); lanes.clear(); rowsCache.clear(); clouds.clear();
  for (const g of tree.groups) for (const e of g.entries) S.entries.set(e.id, e);
  const kept = S.checked.filter(id => S.entries.has(id));
  if (kept.length !== S.checked.length) { S.checked = kept; localStorage.setItem('eneview-checked', JSON.stringify(kept)); }
  emit('workspace'); emit('checked');
}
export async function loadWorkspace() { setTree(await api('/api/workspace')); }
export function updateEntry(summary) {             // after a source file was located by hand
  S.entries.set(summary.id, summary); details.delete(summary.id);
  for (const g of S.tree.groups) { const k = g.entries.findIndex(e => e.id === summary.id); if (k >= 0) g.entries[k] = summary; }
  emit('workspace'); emit('media', summary.id);
}

export const entry = id => S.entries.get(id);
export const version = (e, v) => e && e.versions.find(x => x.id === v);
export const playVersion = e => e && version(e, e.play_version);
export const sectionOf = (e, key) => e && e.sections.find(s => s.key === key);
export async function getDetail(id) { if (!details.has(id)) details.set(id, api('/api/entry/' + id)); return details.get(id); }
export async function getLanes(id) { if (!lanes.has(id)) lanes.set(id, api(`/api/entry/${id}/lanes`)); return lanes.get(id); }
export async function getCloud(id, parse) {         // every row of the title's largest space as points in 3D, with its nearest rows
  if (!clouds.has(id)) clouds.set(id, fetch(`/api/entry/${id}/cloud`).then(async r => { if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return parse(await r.arrayBuffer()); }));
  return clouds.get(id).catch(err => { clouds.delete(id); throw err; });
}
export async function getRows(id, sec) {            // every row of a section, as columns
  const k = id + '|' + sec.key;
  if (!rowsCache.has(k)) { if (rowsCache.size > 12) rowsCache.delete(rowsCache.keys().next().value); rowsCache.set(k, api(`/api/entry/${id}/rows?` + qs({ s: sec.id, v: sec.version }))); }
  return rowsCache.get(k);
}

/* ---- the address: #/explore?e=<entry>&s=<section key>&i=<row>   |   #/compare?tab=<side|matrix|structure> */
export function select(patch, { play = false, replace = false } = {}) {
  const n = { ...S.sel, ...patch };
  if (patch.entry !== undefined && patch.entry !== S.sel.entry && patch.key === undefined) { n.key = null; n.row = null; }
  if (patch.key !== undefined && patch.key !== S.sel.key && patch.row === undefined) n.row = null;
  S.autoplay = play;
  go('#/explore?' + qs({ e: n.entry, s: n.key, i: n.row }), replace);
}
export function go(hash, replace = false) {
  if (location.hash === hash) return route();
  if (replace) { history.replaceState(null, '', hash); route(); } else location.hash = hash;
}
export function route() {
  const h = location.hash || '#/explore', [path, query = ''] = h.slice(2).split('?'), p = new URLSearchParams(query);
  S.view = path === 'compare' ? 'compare' : 'explore';
  if (S.view === 'compare') S.tab = p.get('tab') || S.tab || 'side';
  else {
    const e = p.get('e'), i = p.get('i');
    S.sel = { entry: e && S.entries.has(e) ? e : null, key: p.get('s') || null, row: i == null || i === '' ? null : +i };
    if (!S.sel.entry) { S.sel.key = null; S.sel.row = null; }
    else if (S.sel.key && !sectionOf(entry(S.sel.entry), S.sel.key)) { S.sel.key = null; S.sel.row = null; }
  }
  emit('route');
  if (S.view === 'explore') emit('select'); else emit('compare');
}

export function toggleChecked(id, on) {
  const has = S.checked.includes(id);
  if (on === undefined) on = !has;
  if (on && !has) { if (S.checked.length >= MAX_COMPARE) { toast(`At most ${MAX_COMPARE} titles are compared at once`); emit('checked'); return; } S.checked.push(id); }
  else if (!on && has) S.checked = S.checked.filter(x => x !== id);
  localStorage.setItem('eneview-checked', JSON.stringify(S.checked));
  emit('checked');
}

/* the embedding model: loaded only when the user asks for it, then polled until it is there */
let polling = null;
export async function loadModel() {
  if (S.status.model.state === 'loaded' || polling) return;
  try { await api('/api/model/load', { method: 'POST' }); } catch (e) { return toast(e.message); }
  S.status.model.state = 'loading'; emit('status');
  polling = setInterval(async () => {
    try { const st = await loadStatus(); if (st.model.state === 'loaded' || st.model.state === 'error') { clearInterval(polling); polling = null; if (st.model.state === 'error') toast('The model did not load: ' + st.model.error); } }
    catch { clearInterval(polling); polling = null; }
  }, 1500);
}
