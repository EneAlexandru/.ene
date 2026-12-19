/* eneview - start: the panes, the address, the theme, the model pill. */
import { $, $$, on, toast } from './util.js';
import { S, loadModel, loadStatus, loadWorkspace, route } from './store.js';
import { initTree } from './tree.js';
import { initExplorer } from './explorer.js';
import { initInspector } from './inspector.js';
import { initCompare } from './compare.js';
import { initImporter } from './importer.js';

function theme() {
  const order = ['auto', 'light', 'dark'], btn = $('#theme-btn');
  const apply = t => { if (t === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t; btn.title = 'theme: ' + t; };
  let cur = localStorage.getItem('eneview-theme') || 'auto';
  apply(cur);
  btn.onclick = () => { cur = order[(order.indexOf(cur) + 1) % 3]; localStorage.setItem('eneview-theme', cur); apply(cur); route(); };
}

function modelPill() {
  const pill = $('#model-pill'), m = S.status.model, dot = pill.querySelector('.dot');
  dot.className = 'dot ' + ({ loaded: 'ok', loading: 'busy', error: 'err' }[m.state] || '');
  pill.lastElementChild.textContent = m.state === 'loaded' ? `model: ${m.name || 'loaded'} · ${m.device || ''}${m.vram_gib ? ' · ' + m.vram_gib + ' GiB' : ''}` : m.state === 'loading' ? 'model: loading…' : m.state === 'error' ? 'model: failed' : 'model: not loaded';
  pill.title = m.state === 'loaded' ? 'The embedding model is loaded: queries are available in Compare.' : m.state === 'error' ? (m.error || '') : 'The embedding model serves text / picture / sound queries only. Click to load it (it takes GPU memory).';
}

async function boot() {
  theme();
  initTree(); initExplorer(); initInspector(); initCompare(); initImporter();
  on('status', modelPill);
  on('status', () => { for (const id of ['add-folder', 'add-files', 'browse', 'rescan']) $('#' + id).style.display = S.status.local ? '' : 'none'; });
  on('route', () => {
    $('#app').classList.toggle('compare', S.view === 'compare');
    $$('.view').forEach(v => v.classList.toggle('on', v.id === 'view-' + S.view));
    $$('.nav a').forEach(a => a.classList.toggle('on', a.dataset.view === S.view));
    if (S.view === 'explore') $('.nav a[data-view=explore]').href = location.hash || '#/explore';
  });
  $('#model-pill').onclick = () => { if (S.status.model.state === 'not loaded' || S.status.model.state === 'error') loadModel(); };
  try { await loadStatus(); await loadWorkspace(); } catch (e) { toast('The viewer does not answer: ' + e.message); return; }
  on('workspace', () => route());                // after a change of the workspace the selection may be gone
  window.addEventListener('hashchange', route);
  if (!location.hash && S.tree.titles === 1) history.replaceState(null, '', '#/explore?e=' + [...S.entries.keys()][0]);
  route();
}
boot();
