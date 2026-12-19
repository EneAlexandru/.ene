/* eneview - shared helpers. Vanilla ES modules, no build step. */
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };

/* h:mm:ss, with milliseconds when asked (a row's span is shown to the frame) */
export function fmtT(ms, withMs = false) {
  if (ms == null || !isFinite(ms)) return '';
  const neg = ms < 0; ms = Math.abs(ms);
  const tot = withMs ? Math.round(ms) : Math.floor(ms / 1000) * 1000;
  const s = Math.floor(tot / 1000), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), ss = s % 60;
  return (neg ? '-' : '') + (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(ss).padStart(2, '0') + (withMs ? '.' + String(tot % 1000).padStart(3, '0') : '');
}
export const fmtDur = ms => ms == null ? '' : ms < 1000 ? Math.round(ms) + ' ms' : ms < 60000 ? (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + ' s' : fmtT(ms);
export const fmtB = n => n == null ? '' : n < 1024 ? n + ' B' : n < 1048576 ? (n / 1024).toFixed(1) + ' KB' : n < 1073741824 ? (n / 1048576).toFixed(1) + ' MB' : (n / 1073741824).toFixed(2) + ' GB';
export const fmtN = n => n == null ? '' : Number(n).toLocaleString('en-US');
export const cssVar = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const isDark = () => document.documentElement.dataset.theme === 'dark' || (document.documentElement.dataset.theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);

export async function api(path, opt) {
  if (opt && opt.json !== undefined) opt = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(opt.json) };
  const r = await fetch(path, opt);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { } throw new Error(typeof m === 'string' ? m : JSON.stringify(m)); }
  return (r.headers.get('content-type') || '').includes('json') ? r.json() : r;
}
export const qs = o => Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => encodeURIComponent(k) + '=' + encodeURIComponent(v)).join('&');

let toastT;
export function toast(msg) { const t = $('#toast'); t.textContent = msg; t.style.display = 'block'; clearTimeout(toastT); toastT = setTimeout(() => t.style.display = 'none', 4000); }

/* a tiny event bus between the panes */
const handlers = {};
export const on = (name, fn) => { (handlers[name] ||= []).push(fn); };
export const emit = (name, ...a) => { for (const fn of handlers[name] || []) fn(...a); };

/* sequential ramp (one hue, light -> dark; reversed on the dark surface so "more" always stands out from it) */
const SEQ = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b'].map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
export function seqRGB(v) {
  const ramp = isDark() ? [...SEQ].reverse() : SEQ;
  const x = Math.max(0, Math.min(1, v || 0)) * (ramp.length - 1), i = Math.floor(x), f = x - i, a = ramp[i], b = ramp[Math.min(i + 1, ramp.length - 1)];
  return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)];
}
export const seq = v => { const c = seqRGB(v); return `rgb(${c[0]},${c[1]},${c[2]})`; };

/* diverging pair (blue <-> red through a neutral grey): the sign of a vector component */
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
export function divRGB(v) {       // v in [-1, 1]
  const mid = hex(cssVar('--div-mid')), pole = hex(cssVar(v < 0 ? '--div-neg' : '--div-pos')), f = Math.min(1, Math.abs(v));
  return [0, 1, 2].map(i => Math.round(mid[i] + (pole[i] - mid[i]) * f));
}

/* modalities: one colour and one shape each, the same in the tree, the timeline, the tables and the cloud.
   Three hues (video, audio, image) that stay apart for every kind of colour vision on both surfaces, all pairs compared;
   a fourth hue cannot be added without two of them running together, so text is drawn in the text ink and the shape
   carries the rest (colours: viewer.css, --m-*). */
export const MOD = { text: 'T', image: '▣', video: '▶', audio: '♪', mixed: '◈' };
export const MOD_ORDER = ['video', 'audio', 'image', 'text', 'mixed'];
export const modRank = m => { const k = MOD_ORDER.indexOf(m); return k < 0 ? MOD_ORDER.length : k; };
export const modColor = m => cssVar('--m-' + (MOD_ORDER.includes(m) ? m : 'other'));
export const modIcon = m => `<span class="mod" data-mod="${esc(m)}" title="${esc(m)}"><i></i>${MOD[m] || '·'}</span>`;
/* the shape of a modality as a canvas path centred on (x, y): circle = video, triangle = audio, square = image,
   diamond = text; `mixed` is a circle too and is drawn hollow by its caller */
export function markPath(g, m, x, y, r) {
  g.beginPath();
  if (m === 'audio') { g.moveTo(x, y - r * 1.15); g.lineTo(x + r * 1.1, y + r * 0.85); g.lineTo(x - r * 1.1, y + r * 0.85); g.closePath(); }
  else if (m === 'image') g.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
  else if (m === 'text') { g.moveTo(x, y - r * 1.25); g.lineTo(x + r * 1.25, y); g.lineTo(x, y + r * 1.25); g.lineTo(x - r * 1.25, y); g.closePath(); }
  else g.arc(x, y, r, 0, 6.2832);
}
export const clip = (s, n) => { s = String(s ?? '').replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n - 1) + '…' : s; };

/* media URLs of one version of one entry */
export const frameUrl = (e, v, f, w = 320) => `/media/${e}/${v}/frame?f=${f}&w=${w}&r=2`;   // r: bumped when the pictures a URL returns change, so a browser's cached ones are not shown
export const frameAtUrl = (e, v, ms, w = 320) => `/media/${e}/${v}/frame?ms=${Math.round(ms)}&w=${w}&r=2`;
export const waveUrl = (e, v, ms0, ms1, w = 600, h = 80) => `/media/${e}/${v}/wave?ms0=${ms0}&ms1=${ms1}&w=${w}&h=${h}`;
export const audioUrl = (e, v, ms0, ms1) => `/media/${e}/${v}/audio?ms0=${ms0}&ms1=${ms1}`;

/* the two clocks (SPEC 2.8): axis ms <-> the ms of one version's own file, through its map f_axis = a*f + b */
export function axisToVersionMs(t, ver, axisFps) {
  if (!ver || !ver.fps[0]) return t;
  const fa = t * axisFps[0] / (1000 * axisFps[1]);
  return ((fa - ver.map_b) / (ver.map_a || 1)) * 1000 * ver.fps[1] / ver.fps[0];
}
export function versionToAxisMs(t, ver, axisFps) {
  if (!ver || !ver.fps[0]) return t;
  const f = t * ver.fps[0] / (1000 * ver.fps[1]);
  return (ver.map_a * f + ver.map_b) * 1000 * axisFps[1] / axisFps[0];
}
export const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
