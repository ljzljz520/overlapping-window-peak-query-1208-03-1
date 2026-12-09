'use strict';

/* Lab-bench settlement ledger page.
 * Reads bills from /api/settlement/* (C ledger, 4-worker cold build),
 * drills into one (student, bench) bill, and lets the teacher confirm a
 * reservation's actual loaded start/end from the pressure waveform.
 * Confirming only touches the confirmed interval; dragging the waveform is
 * a pure view action and never changes any charge. */

const el = {
  meta: document.getElementById('ledger-meta'),
  badge: document.getElementById('ledger-badge'),
  editBadge: document.getElementById('edit-badge'),
  total: document.getElementById('total-duration'),
  count: document.getElementById('bill-count'),
  studentFilter: document.getElementById('student-filter'),
  benchFilter: document.getElementById('bench-filter'),
  tableBody: document.getElementById('bill-table').querySelector('tbody'),
  q: document.getElementById('q'),
  drillKey: document.getElementById('drill-key'),
  drillDuration: document.getElementById('drill-duration'),
  drillCounts: document.getElementById('drill-counts'),
  cfRecord: document.getElementById('cf-record'),
  cfStart: document.getElementById('cf-start'),
  cfEnd: document.getElementById('cf-end'),
  cfStatus: document.getElementById('confirm-status'),
  wave: document.getElementById('wave'),
  btnConfirm: document.getElementById('btn-confirm'),
  btnBlank: document.getElementById('btn-blank'),
  btnReload: document.getElementById('btn-reload'),
};

const wctx = el.wave.getContext('2d');

const state = {
  bills: [],
  view: [],          // filtered + sorted bills
  selected: null,    // {student, bench}
  drill: null,       // current /bill response
  editRing: [],
  renderToken: 0,
  drag: null,
};

function fmt(n) {
  return Math.round(n).toLocaleString('en-US');
}
function p95Of(arr) {
  if (!arr.length) return null;
  const c = arr.slice().sort((a, b) => a - b);
  return c[Math.min(c.length - 1, Math.ceil(0.95 * c.length) - 1)];
}
function setStatus(msg, err) {
  el.cfStatus.textContent = msg;
  el.cfStatus.className = 'statusline' + (err ? ' err' : '');
}

async function getJSON(url) {
  const resp = await fetch(url);
  const d = await resp.json();
  if (!resp.ok) throw new Error(d.error || `HTTP ${resp.status}`);
  return d;
}
async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const d = await resp.json();
  if (!resp.ok) throw new Error(d.error || `HTTP ${resp.status}`);
  return d;
}

/* ------------------------------ bills table ----------------------------- */

function applyFilters() {
  const stud = el.studentFilter.value === '' ? null : Number(el.studentFilter.value);
  const bench = el.benchFilter.value === '' ? null : Number(el.benchFilter.value);
  const q = el.q.value.trim();
  let rows = state.bills;
  if (stud !== null) rows = rows.filter((b) => b.student === stud);
  if (bench !== null) rows = rows.filter((b) => b.bench === bench);
  if (q) rows = rows.filter((b) => String(b.student).includes(q) || String(b.bench).includes(q));
  rows = rows.slice().sort((a, b) => b.duration - a.duration || a.student - b.student || a.bench - b.bench);
  state.view = rows;
  renderTable();
}

function renderTable() {
  const tb = el.tableBody;
  tb.innerHTML = '';
  const frag = document.createDocumentFragment();
  for (const b of state.view.slice(0, 500)) {
    const tr = document.createElement('tr');
    if (state.selected && state.selected.student === b.student && state.selected.bench === b.bench) {
      tr.className = 'sel';
    }
    tr.innerHTML =
      `<td>学生 ${b.student}</td><td>台架 ${b.bench}</td>` +
      `<td class="num dur">${fmt(b.duration)}</td>` +
      `<td class="num">${fmt(b.n_reservations)}</td>` +
      `<td class="num">${fmt(b.n_empty)}</td>` +
      `<td class="num">${fmt(b.n_charged)}</td>`;
    tr.addEventListener('click', () => selectBill(b.student, b.bench));
    frag.appendChild(tr);
  }
  tb.appendChild(frag);
  const shown = Math.min(state.view.length, 500);
  el.count.textContent = fmt(state.view.length);
  el.total.textContent = fmt(state.view.reduce((a, b) => a + b.duration, 0));
  if (state.view.length > shown) {
    el.meta.textContent = `显示前 ${shown} 张（共 ${fmt(state.view.length)} 张）`;
  }
}

/* ------------------------------- drill ---------------------------------- */

async function selectBill(student, bench, quiet) {
  state.selected = { student, bench };
  renderTable();
  try {
    const d = await getJSON(`/api/settlement/bill?student=${student}&bench=${bench}`);
    state.drill = d;
    el.drillKey.textContent = `学生 ${student} · 台架 ${bench}`;
    el.drillDuration.textContent = fmt(d.duration) + ' 点';
    el.drillCounts.textContent = `${fmt(d.n_reservations)} / ${fmt(d.reservations.filter(r => r.empty).length)} / ${fmt(d.reservations.filter(r => !r.empty).length)}`;
    if (d.reservations.length) {
      const r = d.reservations[0];
      el.cfRecord.value = r.id;
      el.cfStart.value = r.actual[0];
      el.cfEnd.value = r.actual[1];
    }
    if (!quiet) setStatus(`已载入账单 ${student}/${bench}：${d.reservations.length} 条预约。`);
    drawWaveForDrill();
  } catch (err) {
    setStatus('账单载入失败: ' + err.message, true);
  }
}

/* ------------------------------ waveform -------------------------------- */

function fitCanvas(cv, ctx) {
  const rect = cv.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pw = Math.round(Math.max(1, rect.width) * dpr);
  const ph = Math.round(Math.max(1, rect.height) * dpr);
  if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w: Math.max(1, rect.width), h: Math.max(1, rect.height) };
}

function drillSpan() {
  // Window spans the confirmed intervals of the selected bill (plus margin).
  const rows = state.drill ? state.drill.reservations : [];
  let lo = Infinity, hi = -Infinity;
  for (const r of rows) {
    if (r.actual[1] > r.actual[0]) { lo = Math.min(lo, r.actual[0]); hi = Math.max(hi, r.actual[1]); }
  }
  if (!(hi > lo)) { lo = Number(el.cfStart.value) || 0; hi = lo + 4096; }
  const pad = Math.max(256, Math.round((hi - lo) * 0.12));
  return { l: Math.max(0, lo - pad), r: hi + pad };
}

async function drawWaveForDrill() {
  const token = ++state.renderToken;
  const { l, r } = drillSpan();
  const bucketCap = Math.max(160, Math.round(el.wave.getBoundingClientRect().width));
  try {
    const d = await getJSON(`/api/render?l=${Math.round(l)}&r=${Math.round(r)}&buckets=${bucketCap}`);
    if (token !== state.renderToken) return;
    drawWave(d);
  } catch (err) {
    setStatus('波形载入失败: ' + err.message, true);
  }
}

function drawWave(d) {
  const { w: W, h: H } = fitCanvas(el.wave, wctx);
  const ctx = wctx;
  ctx.clearRect(0, 0, W, H);
  const padL = 8, padR = 8, padT = 8, padB = 16;
  const bw = Math.max(4, W - padL - padR);
  const bh = Math.max(4, H - padT - padB);
  let lo = Math.min(...d.min), hi = Math.max(...d.max);
  const padv = (hi - lo) * 0.1 || 1; lo -= padv; hi += padv;
  const sy = (v) => padT + (1 - (v - lo) / (hi - lo)) * bh;
  const sx = (s) => padL + ((s - d.l) / (d.r - d.l)) * bw;

  ctx.strokeStyle = 'rgba(94,234,212,0.55)';
  ctx.lineWidth = Math.max(1, bw / d.buckets);
  ctx.beginPath();
  for (let i = 0; i < d.buckets; i++) {
    const x = padL + (i / d.buckets) * bw;
    ctx.moveTo(x, sy(d.max[i]));
    ctx.lineTo(x, sy(d.min[i]));
  }
  ctx.stroke();

  // Confirmed intervals of every reservation in this bill.
  ctx.fillStyle = 'rgba(251,191,36,0.12)';
  ctx.strokeStyle = 'rgba(251,191,36,0.8)';
  ctx.lineWidth = 1;
  for (const row of (state.drill ? state.drill.reservations : [])) {
    const a = Math.max(d.l, row.actual[0]), b = Math.min(d.r, row.actual[1]);
    if (b > a) { const x0 = sx(a), x1 = sx(b); ctx.fillRect(x0, padT, x1 - x0, bh); }
  }
  // Highlight the interval currently in the confirm fields.
  const cs = Number(el.cfStart.value), ce = Number(el.cfEnd.value);
  if (ce > cs && cs >= d.l && ce <= d.r) {
    const x0 = sx(cs), x1 = sx(ce);
    ctx.strokeStyle = '#fb7185';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x0, padT, x1 - x0, bh);
  }
  ctx.fillStyle = '#8fa0c8';
  ctx.font = '11px monospace';
  ctx.fillText(`[${fmt(d.l)}, ${fmt(d.r)})`, padL, H - 4);
}

/* ------------------------------ confirm --------------------------------- */

async function confirm(actualStart, actualEnd) {
  if (!state.drill) { setStatus('请先在左侧选择一张账单。', true); return; }
  const record = Number(el.cfRecord.value);
  if (!Number.isInteger(record) || record < 0) { setStatus('预约编号无效。', true); return; }
  const t0 = performance.now();
  try {
    const d = await postJSON('/api/settlement/confirm', {
      record, actual_start: actualStart, actual_end: actualEnd,
    });
    const ms = performance.now() - t0;
    state.editRing.push(ms);
    if (state.editRing.length > 200) state.editRing.shift();
    const p95 = p95Of(state.editRing);
    el.editBadge.textContent = `改动到账 P95(200) ${p95 == null ? '—' : p95.toFixed(1) + ' ms'}`;

    // Replace this bill's row in the local bill list so the change is visible.
    const idx = state.bills.findIndex((b) => b.student === d.student && b.bench === d.bench);
    if (idx >= 0) state.bills[idx] = d;
    applyFilters();
    setStatus(`已确认预约 ${record} → [${fmt(actualStart)}, ${fmt(actualEnd)})；` +
      `学生 ${d.student} / 台架 ${d.bench} 新账 ${fmt(d.duration)} 点（${ms.toFixed(2)} ms 到账）。`);
    await selectBill(d.student, d.bench, true);
    // Re-select preserves drill; refresh totals.
  } catch (err) {
    setStatus('确认失败: ' + err.message, true);
  }
}

/* ------------------------------- events --------------------------------- */

el.btnConfirm.addEventListener('click', () =>
  confirm(Number(el.cfStart.value), Number(el.cfEnd.value)));
el.btnBlank.addEventListener('click', () => {
  // Empty load: collapse to a zero-width interval at the current start.
  const s = Number(el.cfStart.value);
  el.cfEnd.value = s;
  confirm(s, s);
});
el.btnReload.addEventListener('click', () => loadAll(true));
el.studentFilter.addEventListener('change', applyFilters);
el.benchFilter.addEventListener('change', applyFilters);
el.q.addEventListener('input', applyFilters);
[el.cfStart, el.cfEnd].forEach((inp) => inp.addEventListener('input', () => drawWaveForDrill()));

/* Drag on the waveform to pick an actual loaded interval for the confirm
 * fields.  This is a pure view/edit aid: it only fills the inputs. */
el.wave.addEventListener('pointerdown', (e) => {
  const rect = el.wave.getBoundingClientRect();
  state.drag = { x0: e.clientX - rect.left, rect, span: drillSpan() };
  el.wave.setPointerCapture(e.pointerId);
});
el.wave.addEventListener('pointermove', (e) => {
  if (!state.drag) return;
  const x = e.clientX - el.wave.getBoundingClientRect().left;
  const { l, r } = state.drag.span;
  const pxToSample = (px) => l + ((px - 8) / Math.max(4, state.drag.rect.width - 16)) * (r - l);
  const a = pxToSample(state.drag.x0), b = pxToSample(x);
  const s0 = Math.round(Math.max(0, Math.min(a, b)));
  const s1 = Math.round(Math.max(s0, Math.max(a, b)));
  el.cfStart.value = s0;
  el.cfEnd.value = s1;
  drawWaveForDrill();
});
function endWaveDrag(e) {
  if (!state.drag) return;
  state.drag = null;
  try { el.wave.releasePointerCapture(e.pointerId); } catch (_) {}
}
el.wave.addEventListener('pointerup', endWaveDrag);
el.wave.addEventListener('pointercancel', endWaveDrag);

/* -------------------------------- init ---------------------------------- */

async function loadAll(force) {
  try {
    const meta = await getJSON('/api/settlement/meta');
    if (!meta.ready) {
      setStatus('结算数据集未加载（请先运行 make data）。', true);
      el.meta.textContent = 'settlement dataset missing';
      return;
    }
    el.meta.textContent =
      `${fmt(meta.n_reservations)} 预约 · ${fmt(meta.n_bills)} 张账单 · ` +
      `${meta.n_students} 学生 × ${meta.n_benches} 台架 · ${meta.threads} 线程账本`;
    const d = await getJSON('/api/settlement/bills');
    state.bills = d.bills;
    populateFilters();
    applyFilters();
    setStatus('账本就绪：选择账单或用教师确认框改实测加载起止点。');
    if (!state.selected && state.view.length) {
      const top = state.view[0];
      selectBill(top.student, top.bench);
    } else if (force && state.selected) {
      selectBill(state.selected.student, state.selected.bench);
    }
  } catch (err) {
    setStatus('账本载入失败: ' + err.message + '（请确认 server.py 已启动）', true);
  }
}

function populateFilters() {
  const students = [...new Set(state.bills.map((b) => b.student))].sort((a, b) => a - b);
  const benches = [...new Set(state.bills.map((b) => b.bench))].sort((a, b) => a - b);
  for (const s of students) {
    const o = document.createElement('option'); o.value = s; o.textContent = `学生 ${s}`;
    el.studentFilter.appendChild(o);
  }
  for (const b of benches) {
    const o = document.createElement('option'); o.value = b; o.textContent = `台架 ${b}`;
    el.benchFilter.appendChild(o);
  }
}

const ro = new ResizeObserver(() => drawWaveForDrill());
ro.observe(el.wave);

loadAll(false);
