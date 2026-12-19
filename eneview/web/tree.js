/* eneview - the left pane: folder -> file / title -> part -> sections. A tick puts a title in the comparison. */
import { $, api, esc, fmtN, fmtT, modIcon, on, toast } from './util.js';
import { S, select, setTree, toggleChecked } from './store.js';

const open = new Set(JSON.parse(sessionStorage.getItem('eneview-open') || '[]'));
let filter = '';

function mediaBadge(e) {
  const tl = e.versions.filter(v => v.timeline);
  if (!tl.length) return '';
  const have = tl.filter(v => v.media && v.media.path).length;
  return have === tl.length ? '<span class="badge ok" title="source file found">▶</span>'
    : `<span class="badge warn" title="${esc(tl.map(v => v.media.note || '').join('; '))}">no film</span>`;
}

function entryHtml(e) {
  const isOpen = open.has(e.id) || S.sel.entry === e.id || (filter && e.sections.some(s => s.id.toLowerCase().includes(filter)));
  let h = `<div class="te ${S.sel.entry === e.id ? 'sel' : ''}" data-e="${e.id}">
    <div class="te-head" title="${esc(e.path)}"><span class="tw">${isOpen ? '▼' : '▶'}</span>
      <input type="checkbox" ${S.checked.includes(e.id) ? 'checked' : ''} title="compare">
      <div class="nm"><b>${esc(e.name)}${e.year ? ` <span class="muted" style="display:inline;font-weight:400">(${e.year})</span>` : ''}</b>
      <span>${esc(e.file)} · ${fmtT(e.duration_ms)} · ${fmtN(e.n_rows)} rows</span></div>
      ${e.hash_ok ? '' : '<span class="badge bad" title="a packet fails its sha256">damaged</span>'}${mediaBadge(e)}</div>`;
  if (isOpen) {
    const many = e.versions.length > 1;
    for (const part of ['title', 'timeline']) {
      const secs = e.sections.filter(s => s.part === part && (!filter || s.id.toLowerCase().includes(filter) || e.name.toLowerCase().includes(filter) || e.file.toLowerCase().includes(filter)));
      if (!secs.length) continue;
      h += `<div class="tp">${part === 'title' ? 'Title part' : 'Timeline'}</div>`;
      for (const s of secs) h += `<div class="ts ${S.sel.entry === e.id && S.sel.key === s.key ? 'sel' : ''}" data-k="${esc(s.key)}" data-mod="${esc(s.modality)}" title="${esc(`${s.role} · ${s.modality}${s.lang ? ' · ' + s.lang : ''} · ${s.space}/${s.quant}/${s.dim}`)}">
        ${modIcon(s.modality)}<span class="id">${esc(s.id)}${many ? ` <span class="muted">@${s.version.slice(0, 6)}</span>` : ''}</span><span class="n">${fmtN(s.count)}</span></div>`;
    }
  }
  return h + '</div>';
}

function render() {
  const host = $('#tree'), t = S.tree;
  if (!t) return;
  let h = '';
  for (const g of t.groups) {
    const es = g.entries.filter(e => !filter || e.name.toLowerCase().includes(filter) || e.file.toLowerCase().includes(filter) || e.sections.some(s => s.id.toLowerCase().includes(filter)));
    if (filter && !es.length) continue;
    const parts = g.path.split(/[\\/]/).filter(Boolean), short = g.path === 'dropped' ? 'dropped into the page' : parts.slice(-2).join(' / ');
    h += `<div class="tg" data-g="${esc(g.path)}"><span class="p" title="${esc(g.path)}">${esc(short)}</span>
      ${S.status && S.status.local && (g.removable || g.files.length) ? '<button title="remove from the workspace (files stay on disk)">✕</button>' : ''}</div>`;
    h += es.map(entryHtml).join('') || '<div class="tp">no .ene files here</div>';
  }
  host.innerHTML = h;
  $('#tree-foot').innerHTML = `${t.titles} title${t.titles === 1 ? '' : 's'} in ${t.items.length} place${t.items.length === 1 ? '' : 's'}` +
    t.errors.map(x => `<div class="err" title="${esc(x.error)}">unreadable: ${esc(x.path.split(/[\\/]/).pop())} — ${esc(x.error)}</div>`).join('');
  $('#ws-pill').firstElementChild.textContent = `${t.titles} title${t.titles === 1 ? '' : 's'}`;
}

export function initTree() {
  const host = $('#tree');
  host.addEventListener('click', async ev => {
    const g = ev.target.closest('.tg');
    if (g && ev.target.tagName === 'BUTTON') {
      const grp = S.tree.groups.find(x => x.path === g.dataset.g);
      try { let tree; for (const p of grp.removable ? [grp.path] : grp.files) tree = await api('/api/workspace/remove', { json: { path: p } }); if (tree) setTree(tree); } catch (e) { toast(e.message); }
      return;
    }
    const te = ev.target.closest('.te'); if (!te) return;
    const id = te.dataset.e;
    if (ev.target.tagName === 'INPUT') return toggleChecked(id, ev.target.checked);
    const ts = ev.target.closest('.ts');
    if (ts) return select({ entry: id, key: ts.dataset.k, row: null });
    if (ev.target.classList.contains('tw')) { if (open.has(id)) open.delete(id); else open.add(id); if (S.sel.entry === id && !open.has(id)) { /* the selected title stays open */ } sessionStorage.setItem('eneview-open', JSON.stringify([...open])); return render(); }
    open.add(id); sessionStorage.setItem('eneview-open', JSON.stringify([...open]));
    select({ entry: id, key: null, row: null });
  });
  $('#tree-filter').addEventListener('input', e => { filter = e.target.value.trim().toLowerCase(); render(); });
  on('workspace', render); on('select', render); on('checked', render); on('status', render);
}
