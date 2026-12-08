'use strict';

/* Pressure waveform overlap selector — vanilla JS canvas client.
 * All query semantics live in the C RMQ backend; this file only renders
 * decimated waveforms, maps pointer coordinates to samples and draws the
 * selection / max line / first-peak marker. */

const mainCv = document.getElementById('main');
const miniCv = document.getElementById('mini');
const mctx = mainCv.getContext('2d');
const xctx = miniCv.getContext('2d');

const el = {
  metaLine: document.getElementById('meta-line'),
  latBadge: document.getElementById('lat-badge'),
  rng: document.getElementById('rng'),
  width: document.getElementById('width'),
  maxval: document.getElementById('maxval'),
  peakidx: document.getElementById('peakidx'),
  lat: document.getElementById('lat'),
  p95: document.getElementById('p95'),
  qcount: document.getElementById('qcount'),
  span: document.getElementById('span'),
  status: document.getElementById('status'),
  btnJump: document.getElementById('btn-jump'),
};

const PLOT = { padL: 64, padR: 16, padT: 16, padB: 28 };
const MINI_PAD = 4;

const state = {
  n: 16000000,
  viewL: 0,
  viewR: 16000000,
  sel: null,        // {l,r}
  peak: null,      // {index,value}
  render: null,    // {l,r,buckets,min,max}
  overview: null,
  features: null,
  qSeq: 0,
  qCount: 0,
  latRing: [],
  drag: null,
  miniDrag: null,
  renderToken: 0,
  hover: null,
};

/* ----------------------------- formatting ----------------------------- */

function fmtSample(s) {
  return Math.round(s).toLocaleString('en-US');
}
function fmtCompact(s) {
  s = Math.round(s);
  if (s >= 1e6) return (s / 1e6).toFixed(s >= 1e7 ? 0 : 2) + 'M';
  if (s >= 1e3) return (s / 1e3).toFixed(s >= 1e5 ? 0 : 1) + 'k';
  return String(s);
}
function fmtVal(v) {
  const a = Math.abs(v);
  if (a !== 0 && (a >= 10000 || a < 0.01)) return v.toExponential(2);
  return v.toFixed(a >= 100 ? 1 : 2);
}
function p95Of(arr) {
  if (!arr.length) return null;
  const c = arr.slice().sort((a, b) => a - b);
  const idx = Math.min(c.length - 1, Math.ceil(0.95 * c.length) - 1);
  return c[idx];
}
function setStatus(msg, isErr) {
  el.status.textContent = msg;
  el.status.className = 'statusline' + (isErr ? ' err' : '');
}

/* ----------------------------- canvas utils ---------------------------- */

function fitCanvas(cv, ctx) {
  const rect = cv.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  if (cv.width !== pw || cv.height !== ph) {
    cv.width = pw;
    cv.height = ph;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h };
}

function mainBox(W, H) {
  return {
    x0: PLOT.padL,
    y0: PLOT.padT,
    w: Math.max(10, W - PLOT.padL - PLOT.padR),
    h: Math.max(10, H - PLOT.padT - PLOT.padB),
  };
}
function sx(s, b) {
  return b.x0 + ((s - state.viewL) / (state.viewR - state.viewL)) * b.w;
}
function ss(x, b) {
  return state.viewL + ((x - b.x0) / b.w) * (state.viewR - state.viewL);
}
function clampSample(s) {
  return Math.max(0, Math.min(state.n, s));
}
function sy(v, ymin, ymax, b) {
  if (ymax - ymin < 1e-12) { ymax += 1; ymin -= 1; }
  return b.y0 + (1 - (v - ymin) / (ymax - ymin)) * b.h;
}
function relPos(e, cv) {
  const r = cv.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

function chip(ctx, text, x, y, color, align) {
  ctx.font = '600 12px "SFMono-Regular", Consolas, monospace';
  const tw = ctx.measureText(text).width;
  const padX = 7, h = 20;
  let bx = x;
  if (align === 'left') bx = x;
  else if (align === 'right') bx = x - tw - padX * 2;
  else bx = x - tw / 2 - padX;
  bx = Math.max(4, Math.min(bx, ctx.canvas.clientWidth - tw - padX * 2 - 4));
  const by = y - h / 2;
  ctx.fillStyle = 'rgba(10,16,34,0.88)';
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect ? ctx.roundRect(bx, by, tw + padX * 2, h, 6) : ctx.rect(bx, by, tw + padX * 2, h);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText(text, bx + padX, y + 0.5);
}

/* ------------------------------- drawing ------------------------------- */

function drawMain() {
  const { w: W, h: H } = fitCanvas(mainCv, mctx);
  const b = mainBox(W, H);
  const ctx = mctx;
  ctx.clearRect(0, 0, W, H);

  const r = state.render;
  let ymin = -1, ymax = 1;
  if (r && r.l === Math.round(state.viewL) && r.r === Math.round(state.viewR) && r.max.length) {
    ymin = Math.min(...r.min);
    ymax = Math.max(...r.max);
    const pad = (ymax - ymin) * 0.08 || 1;
    ymin -= pad; ymax += pad;
  } else if (state.peak) {
    ymin = state.peak.value - 1; ymax = state.peak.value + 1;
  }

  /* grid + y labels */
  ctx.font = '11px "SFMono-Regular", Consolas, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const yTicks = 5;
  ctx.lineWidth = 1;
  for (let i = 0; i <= yTicks; i++) {
    const v = ymin + (ymax - ymin) * i / yTicks;
    const y = sy(v, ymin, ymax, b);
    ctx.strokeStyle = 'rgba(143,160,200,0.14)';
    ctx.beginPath(); ctx.moveTo(b.x0, y); ctx.lineTo(b.x0 + b.w, y); ctx.stroke();
    ctx.fillStyle = '#8fa0c8';
    ctx.fillText(fmtVal(v), b.x0 - 8, y);
  }

  /* x ticks */
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xTicks = 7;
  for (let i = 0; i <= xTicks; i++) {
    const s = state.viewL + (state.viewR - state.viewL) * i / xTicks;
    const x = sx(s, b);
    ctx.strokeStyle = 'rgba(143,160,200,0.10)';
    ctx.beginPath(); ctx.moveTo(x, b.y0); ctx.lineTo(x, b.y0 + b.h); ctx.stroke();
    ctx.fillStyle = '#8fa0c8';
    ctx.fillText(fmtCompact(s), x, b.y0 + b.h + 7);
  }

  /* waveform min/max columns */
  if (r && r.l === Math.round(state.viewL) && r.r === Math.round(state.viewR) && r.max.length) {
    ctx.strokeStyle = 'rgba(94,234,212,0.55)';
    ctx.lineWidth = Math.max(1, b.w / r.buckets);
    ctx.beginPath();
    for (let i = 0; i < r.buckets; i++) {
      const x = b.x0 + (i / r.buckets) * b.w;
      const yHi = sy(r.max[i], ymin, ymax, b);
      const yLo = sy(r.min[i], ymin, ymax, b);
      ctx.moveTo(x, yHi);
      ctx.lineTo(x, yLo);
    }
    ctx.stroke();
  }

  /* hover crosshair */
  if (state.hover && !state.drag && state.hover.x >= b.x0 && state.hover.x <= b.x0 + b.w) {
    ctx.strokeStyle = 'rgba(230,236,255,0.25)';
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(state.hover.x, b.y0);
    ctx.lineTo(state.hover.x, b.y0 + b.h);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  /* selection rectangle */
  if (state.sel) {
    const xL = sx(state.sel.l, b);
    const xR = sx(state.sel.r, b);
    const xa = Math.max(b.x0, Math.min(xL, xR));
    const xb = Math.min(b.x0 + b.w, Math.max(xL, xR));
    if (xb > xa) {
      ctx.fillStyle = 'rgba(251,191,36,0.10)';
      ctx.fillRect(xa, b.y0, xb - xa, b.h);
      ctx.strokeStyle = 'rgba(251,191,36,0.85)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(xa, b.y0, xb - xa, b.h);
      ctx.setLineDash([]);
    }
  }

  /* max line + first-peak marker */
  if (state.peak && state.sel) {
    const p = state.peak;
    const yp = sy(p.value, ymin, ymax, b);
    const xL = sx(state.sel.l, b);
    const xR = sx(state.sel.r, b);
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(Math.max(b.x0, Math.min(xL, xR)), yp);
    ctx.lineTo(Math.min(b.x0 + b.w, Math.max(xL, xR)), yp);
    ctx.stroke();

    const xp = sx(p.index, b);
    if (xp >= b.x0 - 2 && xp <= b.x0 + b.w + 2) {
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(xp, b.y0); ctx.lineTo(xp, b.y0 + b.h); ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#fb7185';
      ctx.beginPath();
      ctx.arc(xp, yp, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = 1.2;
      ctx.stroke();

      const label = `首峰 #${fmtSample(p.index)}  ${p.value.toFixed(3)}`;
      const align = xp > b.x0 + b.w * 0.62 ? 'right' : 'left';
      chip(ctx, label, xp + (align === 'right' ? -8 : 8), b.y0 + 14, '#fb7185', align);
    }
  }
}

function drawMini() {
  const { w: W, h: H } = fitCanvas(miniCv, xctx);
  const ctx = xctx;
  ctx.clearRect(0, 0, W, H);
  const pw = W - MINI_PAD * 2;
  const ph = H - MINI_PAD * 2;
  const mx = (s) => MINI_PAD + (s / state.n) * pw;

  const o = state.overview;
  if (o && o.max.length) {
    let lo = Math.min(...o.min), hi = Math.max(...o.max);
    const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
    const my = (v) => MINI_PAD + (1 - (v - lo) / (hi - lo)) * ph;
    ctx.strokeStyle = 'rgba(94,234,212,0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < o.buckets; i++) {
      const x = MINI_PAD + (i / o.buckets) * pw;
      ctx.moveTo(x, my(o.max[i]));
      ctx.lineTo(x, my(o.min[i]));
    }
    ctx.stroke();
  }

  /* view window */
  const vx0 = mx(state.viewL), vx1 = mx(state.viewR);
  ctx.fillStyle = 'rgba(96,165,250,0.14)';
  ctx.fillRect(vx0, MINI_PAD, Math.max(2, vx1 - vx0), ph);
  ctx.strokeStyle = '#60a5fa';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(vx0, MINI_PAD, Math.max(2, vx1 - vx0), ph);

  if (state.sel) {
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(mx(state.sel.l), MINI_PAD);
    ctx.lineTo(mx(state.sel.l), H - MINI_PAD);
    ctx.moveTo(mx(state.sel.r), MINI_PAD);
    ctx.lineTo(mx(state.sel.r), H - MINI_PAD);
    ctx.stroke();
  }
}

/* ------------------------------- API ---------------------------------- */

async function getJSON(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

async function postQuery(l, r) {
  const resp = await fetch('/api/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ l: Math.round(l), r: Math.round(r) }),
  });
  const d = await resp.json();
  if (!resp.ok) throw new Error(d.error || `HTTP ${resp.status}`);
  return d;
}

let renderTimer = null;
function scheduleRender() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(loadRender, 40);
}

async function loadRender() {
  const token = ++state.renderToken;
  const rect = mainCv.getBoundingClientRect();
  const buckets = Math.max(320, Math.round(rect.width - PLOT.padL - PLOT.padR));
  try {
    const d = await getJSON(
      `/api/render?l=${Math.round(state.viewL)}&r=${Math.round(state.viewR)}&buckets=${buckets}`);
    if (token !== state.renderToken) return;
    state.render = d;
    drawMain();
  } catch (err) {
    setStatus('波形加载失败: ' + err.message, true);
  }
}

function updateReadout(d, ms) {
  if (!d) {
    el.rng.textContent = '—';
    el.width.textContent = '—';
    el.maxval.textContent = '—';
    el.peakidx.textContent = '—';
    el.lat.textContent = '—';
    el.btnJump.disabled = true;
    return;
  }
  el.rng.textContent = `[${fmtSample(d.l)}, ${fmtSample(d.r)})`;
  el.width.textContent = `${fmtSample(d.width)} 点`;
  el.maxval.textContent = d.value.toFixed(4);
  el.peakidx.textContent = `#${fmtSample(d.index)}`;
  if (ms != null) el.lat.textContent = `${ms.toFixed(2)} ms`;
  el.btnJump.disabled = false;
}

async function doQuery(l, r) {
  const seq = ++state.qSeq;
  const t0 = performance.now();
  try {
    const d = await postQuery(l, r);
    if (seq !== state.qSeq) return; // a newer drag event superseded this one
    state.qCount += 1;
    state.peak = { index: d.index, value: d.value };
    state.sel = { l: d.l, r: d.r };
    drawMain(); // marker appears before timing stops
    const fullMs = performance.now() - t0;
    state.latRing.push(fullMs);
    if (state.latRing.length > 200) state.latRing.shift();
    const p95 = p95Of(state.latRing);
    updateReadout(d, fullMs);
    el.qcount.textContent = fmtSample(state.qCount);
    el.p95.textContent = p95 == null ? '—' : `${p95.toFixed(2)} ms`;
    el.latBadge.textContent = `拖拽 P95(200) ${p95 == null ? '—' : p95.toFixed(1) + ' ms'}`;
    setStatus(`已查询 [${fmtSample(d.l)}, ${fmtSample(d.r)})：最高 ${d.value.toFixed(4)}，首峰 #${fmtSample(d.index)}`);
  } catch (err) {
    if (seq === state.qSeq) setStatus('查询失败: ' + err.message, true);
  }
}

/* ----------------------------- view control ---------------------------- */

function setView(l, r, load) {
  l = Math.max(0, Math.round(l));
  r = Math.min(state.n, Math.round(r));
  if (r - l < 2) { r = l + 2; }
  if (r > state.n) { l -= r - state.n; r = state.n; }
  if (l < 0) l = 0;
  state.viewL = l;
  state.viewR = r;
  el.span.textContent = fmtCompact(r - l) + ' 点';
  drawMain();
  drawMini();
  if (load !== false) scheduleRender();
}

function zoomAt(sample, factor) {
  const span = state.viewR - state.viewL;
  const ns = Math.max(32, Math.min(state.n, span * factor));
  const ratio = (sample - state.viewL) / span;
  setView(sample - ratio * ns, sample - ratio * ns + ns);
}

function jumpToPeak() {
  if (!state.peak) return;
  const p = state.peak.index;
  const cur = state.viewR - state.viewL;
  const ns = Math.min(cur, 4096);
  setView(p - ns / 2, p + ns / 2);
  setStatus(`已跳转到首个峰值采样点 #${fmtSample(p)}（视窗 ${fmtCompact(ns)} 点）`);
}

function clearSelection() {
  state.sel = null;
  state.peak = null;
  updateReadout(null);
  drawMain();
  drawMini();
  setStatus('已清除选区');
}

/* ------------------------------ events --------------------------------- */

mainCv.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  const b = mainBox(mainCv.clientWidth, mainCv.clientHeight);
  const p = relPos(e, mainCv);
  state.drag = { startX: p.x, startS: clampSample(ss(p.x, b)), pointerId: e.pointerId };
  mainCv.setPointerCapture(e.pointerId);
  state.sel = null;
  state.peak = null;
  updateReadout(null);
  drawMain();
});

mainCv.addEventListener('pointermove', (e) => {
  const b = mainBox(mainCv.clientWidth, mainCv.clientHeight);
  const p = relPos(e, mainCv);
  if (state.drag) {
    const s = clampSample(ss(p.x, b));
    const l = Math.min(state.drag.startS, s);
    const r = Math.max(state.drag.startS, s);
    if (r - l >= 1) {
      state.sel = { l: Math.round(l), r: Math.round(r) };
      state.peak = null;
      drawMain();
      doQuery(state.sel.l, state.sel.r);
    }
  } else {
    state.hover = { x: p.x, y: p.y };
    drawMain();
  }
});

function endDrag(e) {
  if (!state.drag) return;
  const wasDrag = state.drag;
  state.drag = null;
  try { mainCv.releasePointerCapture(wasDrag.pointerId); } catch (_) { /* noop */ }
  if (state.sel) doQuery(state.sel.l, state.sel.r);
}
mainCv.addEventListener('pointerup', endDrag);
mainCv.addEventListener('pointercancel', endDrag);
mainCv.addEventListener('pointerleave', () => { state.hover = null; drawMain(); });

mainCv.addEventListener('wheel', (e) => {
  e.preventDefault();
  const b = mainBox(mainCv.clientWidth, mainCv.clientHeight);
  const p = relPos(e, mainCv);
  zoomAt(ss(p.x, b), Math.exp(e.deltaY * 0.0012));
}, { passive: false });

miniCv.addEventListener('pointerdown', (e) => {
  const p = relPos(e, miniCv);
  state.miniDrag = { pointerId: e.pointerId };
  miniCv.setPointerCapture(e.pointerId);
  miniNavigate(p.x);
});
miniCv.addEventListener('pointermove', (e) => {
  if (!state.miniDrag) return;
  miniNavigate(relPos(e, miniCv).x);
});
function endMini(e) {
  if (!state.miniDrag) return;
  state.miniDrag = null;
  try { miniCv.releasePointerCapture(e.pointerId); } catch (_) { /* noop */ }
}
miniCv.addEventListener('pointerup', endMini);
miniCv.addEventListener('pointercancel', endMini);

function miniNavigate(xCss) {
  const W = miniCv.clientWidth;
  const s = (xCss - MINI_PAD) / (W - MINI_PAD * 2) * state.n;
  const span = state.viewR - state.viewL;
  setView(s - span / 2, s + span / 2);
}

document.getElementById('btn-reset').addEventListener('click', () => {
  state.sel = null; state.peak = null;
  updateReadout(null);
  setView(0, state.n);
  setStatus('已重置为完整全景');
});
document.getElementById('btn-zoom-in').addEventListener('click', () => {
  zoomAt((state.viewL + state.viewR) / 2, 0.5);
});
document.getElementById('btn-zoom-out').addEventListener('click', () => {
  zoomAt((state.viewL + state.viewR) / 2, 2);
});
el.btnJump.addEventListener('click', jumpToPeak);
document.getElementById('btn-clear').addEventListener('click', clearSelection);

document.getElementById('btn-feature-spikes').addEventListener('click', () => {
  const f = state.features && state.features.spike_pairs[0];
  if (!f) return;
  const m = Math.max(2000, f.separation / 2 + 512);
  setView(f.p1 - m, f.p2 + m);
  state.sel = { l: f.p1 - 64, r: f.p2 + 65 };
  doQuery(state.sel.l, state.sel.r);
});
document.getElementById('btn-feature-plateau').addEventListener('click', () => {
  const list = (state.features && state.features.plateaus) || [];
  const p = list.find((x) => x.width >= 1024) || list[0];
  if (!p) return;
  setView(p.start - 1024, p.end + 1024);
  state.sel = { l: p.start, r: p.end };
  doQuery(state.sel.l, state.sel.r);
});
document.getElementById('btn-feature-negative').addEventListener('click', () => {
  const z = state.features && state.features.negative_zones[0];
  if (!z) return;
  setView(z.start - 256, z.end + 256);
  state.sel = { l: z.start, r: z.end };
  doQuery(state.sel.l, state.sel.r);
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && state.peak) { e.preventDefault(); jumpToPeak(); }
  if (e.key === 'Escape') { clearSelection(); }
});

const ro = new ResizeObserver(() => { drawMain(); drawMini(); });
ro.observe(mainCv);
ro.observe(miniCv);

/* ------------------------------- init --------------------------------- */

async function init() {
  try {
    const meta = await getJSON('/api/meta');
    state.n = meta.n;
    el.metaLine.textContent =
      `n=${meta.n.toLocaleString()} · float32 · 引擎索引 ${meta.engine_index_mib} MiB · 单线程 C RMQ`;
    drawMain();
    drawMini();
    const [ov, feats] = await Promise.all([
      getJSON('/api/overview?buckets=2048'),
      getJSON('/api/features'),
    ]);
    state.overview = ov;
    state.features = feats;
    drawMini();
    setView(0, state.n);
    setStatus('就绪：在波形上按住左键拖动选择区间，峰标会标出首个最高采样点');
  } catch (err) {
    setStatus('初始化失败（请确认 server.py 已启动）: ' + err.message, true);
  }
}
init();
