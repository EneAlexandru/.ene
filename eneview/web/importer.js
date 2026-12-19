/* eneview - the ways files get into the workspace from the page: the native dialog, the path browser, drag and drop;
   and "Locate…" for a version whose source file was not found.
   Drag and drop: a dropped file reaches the page as bytes, never as a path, so the `.ene` is uploaded and kept by the viewer;
   its film then has to be found by name under the workspace folders, or located by hand. `webkitGetAsEntry()` is only valid
   inside the drop handler (call it before any await); `readEntries()` returns a batch and is called until it returns none. */
import { $, api, el, esc, fmtB, toast } from './util.js';
import { S, setTree, updateEntry } from './store.js';

async function add(paths) {
  if (!paths.length) return;
  try {
    const r = await api('/api/workspace/add', { json: { paths } });
    setTree(r.tree);
    toast(r.refused.length ? `Not added (not a folder or a .ene file): ${r.refused.join(', ')}` : `Workspace: ${r.tree.titles} title${r.tree.titles === 1 ? '' : 's'}`);
  } catch (e) { toast(e.message); }
}

export async function addByDialog(kind) {
  try { const r = await api('/api/dialog', { json: { kind } }); await add(r.paths); }
  catch (e) { toast(e.message + ' — use Browse instead'); browse('ene'); }
}

/* the path browser: folders and .ene files (kind 'ene'), or media files (kind 'media', one file picked) */
export function browse(kind = 'ene', onPick = null, start = '') {
  const back = $('#modal'), picked = new Set();
  const m = el(`<div class="modal"><header><h3>${kind === 'ene' ? 'Add to the workspace' : 'Locate the source file'}</h3><button class="icon-btn" data-x>✕</button></header>
    <div style="display:flex;gap:8px;padding:8px 16px 0"><button class="icon-btn" data-up title="parent folder">↑</button><input type="text" spellcheck="false" placeholder="a path, then Enter"></div>
    <div class="body"></div>
    <footer><span class="small muted" data-n style="flex:1"></span>${kind === 'ene' ? '<button class="btn ghost" data-folder>Add this folder</button><button class="btn" data-files disabled>Add the selected files</button>' : ''}</footer></div>`);
  back.innerHTML = ''; back.appendChild(m); back.classList.add('on');
  const body = m.querySelector('.body'), input = m.querySelector('input'), close = () => { back.classList.remove('on'); back.innerHTML = ''; };
  let cur = { path: '', parent: null };
  const sync = () => { if (kind !== 'ene') return; m.querySelector('[data-files]').disabled = !picked.size; m.querySelector('[data-n]').textContent = picked.size ? `${picked.size} file${picked.size === 1 ? '' : 's'} selected` : 'A folder is scanned with everything under it.'; m.querySelector('[data-folder]').disabled = !cur.path; };
  const load = async path => {
    try {
      cur = await api('/api/fs?' + new URLSearchParams({ path: path || '', kind }));
      input.value = cur.path;
      body.innerHTML = cur.dirs.map(d => `<div class="fsrow" data-d="${esc(d.path)}"><span>📁</span><span class="nm">${esc(d.name)}</span></div>`).join('') +
        cur.files.map(f => `<div class="fsrow" data-f="${esc(f.path)}">${kind === 'ene' ? `<input type="checkbox" ${picked.has(f.path) ? 'checked' : ''}>` : '<span>🎞</span>'}<span class="nm">${esc(f.name)}</span><span class="muted small">${fmtB(f.bytes)}</span></div>`).join('') ||
        '<div class="empty">Nothing to show here.</div>';
      sync();
    } catch (e) { toast(e.message); }
  };
  body.onclick = ev => {
    const d = ev.target.closest('[data-d]'), f = ev.target.closest('[data-f]');
    if (d) return load(d.dataset.d);
    if (!f) return;
    if (kind !== 'ene') { close(); return onPick(f.dataset.f); }
    const box = f.querySelector('input'); if (ev.target !== box) box.checked = !box.checked;
    if (box.checked) picked.add(f.dataset.f); else picked.delete(f.dataset.f);
    sync();
  };
  input.onkeydown = ev => { if (ev.key === 'Enter') load(input.value.trim().replace(/^"|"$/g, '')); };
  m.querySelector('[data-up]').onclick = () => load(cur.parent || '');
  m.querySelector('[data-x]').onclick = close;
  back.onclick = ev => { if (ev.target === back) close(); };
  if (kind === 'ene') {
    m.querySelector('[data-folder]').onclick = () => { close(); add([cur.path]); };
    m.querySelector('[data-files]').onclick = () => { close(); add([...picked]); };
  }
  load(start);
}

/* point a version at its source file: the native dialog, else the path browser */
export async function locate(entryId, ver) {
  const set = async path => {
    try { const r = await api(`/api/entry/${entryId}/media`, { json: { version: ver.id, path } }); updateEntry(r.entry); toast(r.media.size_match === false ? 'Located. Its size differs from the one the description records: this may be another encode.' : 'Located.'); }
    catch (e) { toast(e.message); }
  };
  const e = S.entries.get(entryId), start = e ? e.path.replace(/[\\/][^\\/]*$/, '') : '';
  try { const r = await api('/api/dialog', { json: { kind: 'media', start } }); if (r.paths.length) await set(r.paths[0]); }
  catch { browse('media', set, start); }
}

function readAll(dirEntry) {                 // every entry of a dropped folder: readEntries until it returns nothing
  return new Promise(resolve => {
    const reader = dirEntry.createReader(), out = [];
    const step = () => reader.readEntries(batch => { if (!batch.length) return resolve(out); out.push(...batch); step(); }, () => resolve(out));
    step();
  });
}
async function collect(entry, out) {
  if (entry.isFile) { if (entry.name.toLowerCase().endsWith('.ene')) out.push(await new Promise((res, rej) => entry.file(res, rej))); }
  else if (entry.isDirectory) for (const c of await readAll(entry)) await collect(c, out);
}

export function initImporter() {
  $('#add-folder').onclick = () => addByDialog('folder');
  $('#add-files').onclick = () => addByDialog('files');
  $('#browse').onclick = () => browse('ene');
  $('#rescan').onclick = async () => { try { setTree(await api('/api/workspace/rescan', { method: 'POST' })); toast('Scanned again'); } catch (e) { toast(e.message); } };
  const veil = $('#drop-veil'); let depth = 0;
  const files = ev => ev.dataTransfer && [...ev.dataTransfer.types].includes('Files');
  window.addEventListener('dragenter', ev => { if (files(ev)) { depth++; veil.classList.add('on'); } });
  window.addEventListener('dragleave', ev => { if (files(ev) && --depth <= 0) { depth = 0; veil.classList.remove('on'); } });
  window.addEventListener('dragover', ev => { if (files(ev)) ev.preventDefault(); });
  window.addEventListener('drop', async ev => {
    if (!files(ev)) return;
    ev.preventDefault(); depth = 0; veil.classList.remove('on');
    const entries = [...ev.dataTransfer.items].filter(i => i.kind === 'file').map(i => i.webkitGetAsEntry ? i.webkitGetAsEntry() : null);   // before any await
    const loose = [...ev.dataTransfer.files];
    if (!S.status.local) return toast('Files are added from the computer the viewer runs on');
    const found = [];
    if (entries.some(Boolean)) for (const en of entries) { if (en) await collect(en, found); }
    else found.push(...loose.filter(f => f.name.toLowerCase().endsWith('.ene')));
    if (!found.length) return toast('No .ene file in what was dropped');
    const fd = new FormData(); for (const f of found) fd.append('files', f, f.name);
    toast(`Importing ${found.length} file${found.length === 1 ? '' : 's'}…`);
    try {
      const r = await api('/api/upload', { method: 'POST', body: fd });
      setTree(r.tree);
      toast(`${r.added.length} imported` + (r.refused.length ? `, ${r.refused.length} refused (not .ene files): ${r.refused.join(', ')}` : '') + '. A dropped file brings no path: its film is looked for by name in the workspace folders.');
    } catch (e) { toast(e.message); }
  });
}
