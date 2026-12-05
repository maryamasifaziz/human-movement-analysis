"""
Visual simulation of arm abduction (SIMULATED — not experimental data).

A self-contained 2D explainer: a front-view figure whose arm can be moved
by hand or played through hypothetical movement patterns. The angle is
computed from the figure's shoulder, elbow and hip points with the same
formula the research pipeline applies to MediaPipe landmarks, and the
"simulated features" use the same definitions as the feature-extraction
script (5-frame centred mean, peak = highest smoothed angle).

Nothing on this page comes from the REHAB24-6 recordings, and the
patterns are not labelled correct or incorrect.
"""

import streamlit as st

HTML = r"""
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: transparent; color: #e6ebf5; font-size: 14px;
         font-family: "Source Sans Pro", "Source Sans 3", system-ui, sans-serif; }
  .tabs { display: flex; gap: 6px; margin-bottom: 12px; }
  .tab { background: #0a1426; color: #8fa0bd; border: 1px solid #1c2c4a;
         border-radius: 8px; height: 34px; padding: 0 14px; cursor: pointer;
         font: inherit; font-size: 13px; }
  .tab.on { background: rgba(45,212,191,.12); color: #e6ebf5; border-color: #2dd4bf; }
  .grid3 { display: grid; gap: 12px;
           grid-template-columns: minmax(0,1.05fr) minmax(0,.9fr) minmax(0,1.05fr); }
  .grid2 { display: grid; gap: 12px; grid-template-columns: minmax(0,1.5fr) minmax(0,1fr);
           margin-top: 12px; }
  .gridAB { display: grid; gap: 12px; grid-template-columns: 1fr 1fr; }
  @media (max-width: 800px) { .grid3, .grid2, .gridAB { grid-template-columns: 1fr; } }
  .panel { background: #0e1a30; border: 1px solid #1c2c4a; border-radius: 12px;
           padding: 12px 14px; }
  .panel h4 { margin: 0 0 9px 0; font-size: 13px; font-weight: 600;
              display: flex; justify-content: space-between; align-items: center; }
  .panel h4 span { font-size: 10.5px; font-weight: 600; color: #f6c860;
                   letter-spacing: .08em; text-transform: uppercase; }
  svg.figure { width: 100%; height: 400px; display: block; background: #0a1426;
               border-radius: 8px; }
  .gridAB svg.figure { height: 300px; }
  .lbl { font-size: 10.5px; color: #8fa0bd; letter-spacing: .08em;
         text-transform: uppercase; display: block; margin: 12px 0 5px; }
  .lbl:first-of-type { margin-top: 0; }
  .bigangle { font-size: 38px; font-weight: 650; color: #60a5fa; line-height: 1;
              font-variant-numeric: tabular-nums; }
  .phase { font-size: 15px; font-weight: 600; margin-top: 4px; }
  input[type=range] { width: 100%; accent-color: #2dd4bf; }
  .row { display: flex; gap: 6px; flex-wrap: wrap; }
  button.b, select { background: #0a1426; color: #e6ebf5; border: 1px solid #1c2c4a;
           border-radius: 8px; height: 32px; padding: 0 11px; font: inherit;
           font-size: 13px; cursor: pointer; }
  button.b:hover, select:hover { border-color: #2dd4bf; }
  button.b.primary { background: #2dd4bf; color: #04121a; border-color: #2dd4bf;
                     font-weight: 700; min-width: 84px; }
  button:focus-visible, select:focus-visible, input:focus-visible {
           outline: 2px solid #2dd4bf; outline-offset: 2px; }
  .radio { display: block; padding: 7px 9px; border: 1px solid #1c2c4a;
           border-radius: 8px; margin-bottom: 6px; cursor: pointer; font-size: 13px; }
  .radio:has(input:checked) { border-color: #2dd4bf; background: rgba(45,212,191,.08); }
  .radio small { display: block; color: #8fa0bd; margin-left: 22px; font-size: 12px; }
  .radio input { accent-color: #2dd4bf; margin-right: 6px; }
  .calc { font-family: ui-monospace, "SF Mono", Consolas, monospace; font-size: 12.5px;
          line-height: 1.75; color: #c8d3e6; }
  .calc b { color: #e6ebf5; } .calc .res { color: #60a5fa; font-weight: 700; }
  ol.steps { margin: 10px 0 0; padding-left: 18px; color: #8fa0bd; font-size: 12.5px;
             line-height: 1.5; }
  ol.steps b { color: #e6ebf5; font-weight: 600; }
  .chartbox { width: 100%; height: 230px; }
  .chartbox canvas { width: 100%; height: 100%; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: #8fa0bd; font-weight: 500; font-size: 10.5px;
       letter-spacing: .08em; text-transform: uppercase; padding: 5px 6px;
       border-bottom: 1px solid #1c2c4a; }
  td { padding: 6px; border-bottom: 1px solid #1c2c4a; }
  tr:last-child td { border-bottom: 0; }
  td.v, th.v { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
  .note { color: #8fa0bd; font-size: 12px; line-height: 1.5; margin-top: 8px; }
  .phasebar { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;
              margin-top: 10px; }
  .phasebar div { border: 1px solid #1c2c4a; border-radius: 8px; padding: 6px 8px;
                  font-size: 12px; color: #8fa0bd; text-align: center; }
  .phasebar div.on { border-color: #2dd4bf; color: #e6ebf5;
                     background: rgba(45,212,191,.1); }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
        margin-right: 6px; vertical-align: baseline; }
</style>

<div class="tabs" role="tablist">
  <button class="tab on" data-tab="one">Interactive simulation</button>
  <button class="tab" data-tab="two">Compare two movements</button>
</div>

<!-- ============================================================ TAB 1 -->
<div id="one">
  <div class="grid3">
    <div class="panel">
      <h4>Simulated arm abduction <span>Simulated</span></h4>
      <svg class="figure" id="fig" viewBox="0 0 300 420"></svg>
      <div class="phasebar" id="phasebar">
        <div data-p="start">1 · Start</div><div data-p="raise">2 · Raising</div>
        <div data-p="max">3 · Maximum</div><div data-p="lower">4 · Lowering</div>
      </div>
    </div>

    <div class="panel">
      <h4>Control panel</h4>
      <span class="lbl">Arm angle</span>
      <div class="bigangle" id="angleText">0°</div>
      <div class="phase" id="phaseText">Starting position</div>
      <span class="lbl">Move the arm manually</span>
      <input type="range" id="manual" min="0" max="150" step="1" value="0"
             aria-label="Arm angle">
      <div class="row" id="presets" style="margin-top:6px"></div>
      <span class="lbl">Play a complete repetition</span>
      <div class="row">
        <button class="b primary" id="play">▶ Play</button>
        <button class="b" id="reset">Reset</button>
        <select id="speed" aria-label="Animation speed">
          <option value="0.25">0.25×</option><option value="0.5">0.5×</option>
          <option value="1" selected>1.0×</option><option value="2">2.0×</option>
        </select>
      </div>
      <span class="lbl">Movement pattern (hypothetical)</span>
      <label class="radio"><input type="radio" name="pat" value="smooth" checked>Smooth movement
        <small>Raises and lowers continuously</small></label>
      <label class="radio"><input type="radio" name="pat" value="pause">Pause at the top
        <small>Raises, holds, then lowers</small></label>
      <label class="radio"><input type="radio" name="pat" value="reduced">Reduced range
        <small>Raises to a smaller angle</small></label>
    </div>

    <div class="panel">
      <h4>Live angle calculation</h4>
      <div class="calc" id="calc"></div>
      <ol class="steps">
        <li><b>Locate</b> the shoulder, elbow and hip points.</li>
        <li><b>Upper-arm vector</b> = elbow − shoulder.</li>
        <li><b>Reference vector</b> = hip − shoulder.</li>
        <li><b>Angle</b> = arccos of their normalised dot product.</li>
        <li>Everything happens in the <b>flat image</b>: this is a 2D
            projected angle, not a clinical 3D shoulder angle. If the body
            turns toward or away from the camera, the measured angle
            changes even when the true joint angle does not.</li>
      </ol>
    </div>
  </div>

  <div class="grid2">
    <div class="panel">
      <h4>Simulated angle trajectory <span>Simulated</span></h4>
      <div class="chartbox"><canvas id="chart1"></canvas></div>
    </div>
    <div class="panel">
      <h4>Features of this simulated repetition</h4>
      <table id="feat1"></table>
      <div class="note" id="note1"></div>
    </div>
  </div>
</div>

<!-- ============================================================ TAB 2 -->
<div id="two" style="display:none">
  <div class="gridAB">
    <div class="panel">
      <h4><span style="color:#e6ebf5;font-size:13px;letter-spacing:0;text-transform:none">
        <i class="sw" style="background:#3b82f6"></i>Movement A</span><span>Simulated</span></h4>
      <svg class="figure" id="figA" viewBox="0 0 300 420"></svg>
      <span class="lbl">Pattern</span>
      <select id="patA"><option value="smooth">Smooth</option>
        <option value="pause">Pause at the top</option></select>
      <span class="lbl">Maximum angle: <b id="maxAText">120°</b></span>
      <input type="range" id="maxA" min="30" max="150" step="5" value="120">
      <span class="lbl">Duration: <b id="durAText">4.0 s</b></span>
      <input type="range" id="durA" min="2" max="6" step="0.5" value="4">
    </div>
    <div class="panel">
      <h4><span style="color:#e6ebf5;font-size:13px;letter-spacing:0;text-transform:none">
        <i class="sw" style="background:#d97706"></i>Movement B</span><span>Simulated</span></h4>
      <svg class="figure" id="figB" viewBox="0 0 300 420"></svg>
      <span class="lbl">Pattern</span>
      <select id="patB"><option value="smooth">Smooth</option>
        <option value="pause">Pause at the top</option></select>
      <span class="lbl">Maximum angle: <b id="maxBText">90°</b></span>
      <input type="range" id="maxB" min="30" max="150" step="5" value="90">
      <span class="lbl">Duration: <b id="durBText">3.0 s</b></span>
      <input type="range" id="durB" min="2" max="6" step="0.5" value="3">
    </div>
  </div>
  <div class="row" style="margin:12px 0">
    <button class="b primary" id="play2">▶ Play both</button>
    <button class="b" id="reset2">Reset</button>
  </div>
  <div class="grid2" style="margin-top:0">
    <div class="panel">
      <h4>Angle trajectories <span>Simulated</span></h4>
      <div class="chartbox"><canvas id="chart2"></canvas></div>
    </div>
    <div class="panel">
      <h4>Features side by side</h4>
      <table id="feat2"></table>
      <div class="note">Two repetitions can differ in maximum angle,
        duration and speed at the same time, which is why the project
        describes each repetition with several features rather than a
        single angle.</div>
    </div>
  </div>
</div>

<script>
const FPS = 30, NS = 'http://www.w3.org/2000/svg';
const COLOR_A = '#3b82f6', COLOR_B = '#d97706', ARM = '#60a5fa';

/* ------------------------------------------------------------ geometry */
const S = [112, 118], H = [124, 238];           // right shoulder, right hip (viewer's left)
const UPPER = 64, FORE = 58;
const refAngle = Math.atan2(H[1] - S[1], H[0] - S[0]);
function armPoints(theta) {
  const phi = refAngle + theta * Math.PI / 180;
  const E = [S[0] + UPPER * Math.cos(phi), S[1] + UPPER * Math.sin(phi)];
  const W = [E[0] + FORE * Math.cos(phi), E[1] + FORE * Math.sin(phi)];
  return {E, W, phi};
}
// The same formula the pipeline applies to the landmarks.
function measuredAngle(E) {
  const a = [E[0] - S[0], E[1] - S[1]], r = [H[0] - S[0], H[1] - S[1]];
  const dot = a[0] * r[0] + a[1] * r[1];
  const la = Math.hypot(...a), lr = Math.hypot(...r);
  const cos = Math.max(-1, Math.min(1, dot / (la * lr)));
  return {a, r, dot, la, lr, cos, deg: Math.acos(cos) * 180 / Math.PI};
}

function el(tag, attrs, parent) {
  const node = document.createElementNS(NS, tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(node);
  return node;
}

function buildFigure(svg, accent) {
  svg.innerHTML = '';
  const body = '#2a3d63', limb = {stroke: body, 'stroke-width': 15, 'stroke-linecap': 'round', fill: 'none'};
  el('line', {x1: 20, y1: 402, x2: 280, y2: 402, stroke: '#1c2c4a', 'stroke-width': 2}, svg);
  el('circle', {cx: 150, cy: 62, r: 24, fill: body}, svg);
  el('line', {x1: 150, y1: 84, x2: 150, y2: 104, ...limb, 'stroke-width': 12}, svg);
  el('path', {d: 'M108 112 Q150 100 192 112 L180 240 Q150 250 120 240 Z', fill: body}, svg);
  el('polyline', {points: '188,118 198,180 202,236', ...limb}, svg);         // resting arm
  el('polyline', {points: '132,240 128,318 126,394', ...limb, 'stroke-width': 18}, svg);
  el('polyline', {points: '168,240 172,318 174,394', ...limb, 'stroke-width': 18}, svg);
  const g = {};
  g.arm = el('polyline', {...limb, stroke: '#3a5385'}, svg);
  g.ref = el('line', {x1: S[0], y1: S[1], x2: H[0], y2: H[1], stroke: accent,
                      'stroke-width': 3, 'stroke-dasharray': '7 6', 'stroke-linecap': 'round'}, svg);
  g.vec = el('line', {stroke: accent, 'stroke-width': 4.5, 'stroke-linecap': 'round'}, svg);
  g.arc = el('path', {stroke: accent, 'stroke-width': 2, fill: 'none'}, svg);
  const dot = (p) => { el('circle', {cx: p[0], cy: p[1], r: 8, fill: '#0a1426'}, svg);
                       return el('circle', {cx: p[0], cy: p[1], r: 5.5, fill: accent}, svg); };
  dot(S); dot(H);
  g.elbowHalo = el('circle', {r: 8, fill: '#0a1426'}, svg);
  g.elbow = el('circle', {r: 5.5, fill: accent}, svg);
  const text = (x, y, s, anchor) => { const t = el('text', {x, y, fill: '#8fa0bd', 'font-size': 11,
      'text-anchor': anchor || 'start', 'font-family': 'system-ui, sans-serif'}, svg); t.textContent = s; return t; };
  text(S[0] + 12, S[1] - 12, 'Shoulder');
  text(H[0] + 12, H[1] + 4, 'Hip');
  g.elbowLabel = text(0, 0, 'Elbow', 'end');
  g.angleLabel = el('text', {fill: '#e6ebf5', 'font-size': 17, 'font-weight': 700,
      'text-anchor': 'end', 'font-family': 'system-ui, sans-serif'}, svg);
  return g;
}

function poseFigure(g, theta) {
  const {E, W, phi} = armPoints(theta);
  g.arm.setAttribute('points', `${S[0]},${S[1]} ${E[0]},${E[1]} ${W[0]},${W[1]}`);
  g.vec.setAttribute('x1', S[0]); g.vec.setAttribute('y1', S[1]);
  g.vec.setAttribute('x2', E[0]); g.vec.setAttribute('y2', E[1]);
  for (const c of [g.elbow, g.elbowHalo]) { c.setAttribute('cx', E[0]); c.setAttribute('cy', E[1]); }
  g.elbowLabel.setAttribute('x', E[0] - 10); g.elbowLabel.setAttribute('y', E[1] + (theta > 100 ? -10 : 18));
  const R = 34, p0 = [S[0] + R * Math.cos(refAngle), S[1] + R * Math.sin(refAngle)];
  const p1 = [S[0] + R * Math.cos(phi), S[1] + R * Math.sin(phi)];
  g.arc.setAttribute('d', theta < 0.5 ? '' : `M${p0[0]} ${p0[1]} A${R} ${R} 0 0 1 ${p1[0]} ${p1[1]}`);
  const mid = refAngle + theta * Math.PI / 360;
  g.angleLabel.setAttribute('x', S[0] + 58 * Math.cos(mid) + 4);
  g.angleLabel.setAttribute('y', S[1] + 58 * Math.sin(mid) + 6);
  g.angleLabel.textContent = measuredAngle(E).deg.toFixed(0) + '°';
  return E;
}

/* ------------------------------------------------------------ patterns */
const ease = x => (1 - Math.cos(Math.PI * x)) / 2;
function pattern(kind, maxAngle, duration) {
  const n = Math.round(duration * FPS) + 1, out = [];
  for (let k = 0; k < n; k++) {
    const x = k / (n - 1);
    let v;
    if (kind === 'pause') v = x < 1 / 3 ? ease(x * 3) : x < 2 / 3 ? 1 : ease((1 - x) * 3);
    else v = ease(x < 0.5 ? x * 2 : (1 - x) * 2);
    out.push(maxAngle * v);
  }
  return out;
}
const PRESETS = {smooth: ['smooth', 120, 4], pause: ['pause', 120, 4.2], reduced: ['smooth', 70, 3.2]};

/* ----------------------------- features: same definitions as the pipeline */
function smooth5(values) {
  return values.map((_, i) => {
    let sum = 0, count = 0;
    for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < values.length) { sum += values[j]; count++; }
    return sum / count;
  });
}
function gradient(values, dt) {
  const n = values.length;
  return values.map((_, i) => i === 0 ? (values[1] - values[0]) / dt
      : i === n - 1 ? (values[n - 1] - values[n - 2]) / dt
      : (values[i + 1] - values[i - 1]) / (2 * dt));
}
function features(values) {
  const s = smooth5(values), n = s.length;
  let peak = 0; s.forEach((v, i) => { if (v > s[peak]) peak = i; });
  const raising = peak / FPS, lowering = (n - 1 - peak) / FPS;
  const acc = gradient(gradient(s, 1 / FPS), 1 / FPS);
  return {
    smoothed: s, peak,
    'Maximum angle': [s[peak], '°'], 'Minimum angle': [Math.min(...s), '°'],
    'Total duration': [(n - 1) / FPS, ' s'], 'Raising duration': [raising, ' s'],
    'Lowering duration': [lowering, ' s'],
    'Raising speed': [raising > 0 ? (s[peak] - s[0]) / raising : NaN, ' °/s'],
    'Lowering speed': [lowering > 0 ? (s[peak] - s[n - 1]) / lowering : NaN, ' °/s'],
    'Mean abs. acceleration': [acc.reduce((t, v) => t + Math.abs(v), 0) / n, ' °/s²'],
  };
}
const NAMES = ['Maximum angle', 'Minimum angle', 'Total duration', 'Raising duration',
               'Lowering duration', 'Raising speed', 'Lowering speed', 'Mean abs. acceleration'];
const fmt = ([v, unit]) => isFinite(v) ? v.toFixed(2) + unit : '–';

/* --------------------------------------------------------------- chart */
function fit(canvas) {
  const ratio = window.devicePixelRatio || 1, box = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(box.width * ratio));
  canvas.height = Math.max(1, Math.round(box.height * ratio));
  const ctx = canvas.getContext('2d'); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return [ctx, box.width, box.height];
}
function drawChart(canvas, series, time, peakTime) {
  const [ctx, w, h] = fit(canvas);
  if (w < 5) return;
  const PAD = {l: 42, r: 14, t: 22, b: 28}, pw = w - PAD.l - PAD.r, ph = h - PAD.t - PAD.b;
  const T = Math.max(...series.map(s => (s.values.length - 1) / FPS));
  const X = t => PAD.l + t / T * pw, Y = v => PAD.t + (1 - v / 160) * ph;
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = '#8fa0bd';
  if (peakTime != null) {
    ctx.fillStyle = 'rgba(96,165,250,0.07)'; ctx.fillRect(X(0), PAD.t, X(peakTime) - X(0), ph);
    ctx.fillStyle = '#8fa0bd'; ctx.textAlign = 'center';
    ctx.fillText('RAISING', (X(0) + X(peakTime)) / 2, PAD.t - 7);
    ctx.fillText('LOWERING', (X(peakTime) + X(T)) / 2, PAD.t - 7);
    ctx.strokeStyle = '#8fa0bd'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(X(peakTime), PAD.t); ctx.lineTo(X(peakTime), PAD.t + ph); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.strokeStyle = '#15223c'; ctx.lineWidth = 1; ctx.textAlign = 'right';
  for (let v = 0; v <= 160; v += 40) {
    ctx.beginPath(); ctx.moveTo(PAD.l, Y(v)); ctx.lineTo(w - PAD.r, Y(v)); ctx.stroke();
    ctx.fillText(v + '°', PAD.l - 6, Y(v) + 4);
  }
  ctx.textAlign = 'center';
  for (let s = 0; s <= T + 1e-6; s += 1) ctx.fillText(s + ' s', X(s), h - 8);
  series.forEach((s, index) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
    s.values.forEach((v, k) => k ? ctx.lineTo(X(k / FPS), Y(v)) : ctx.moveTo(X(0), Y(v)));
    ctx.stroke();
    if (s.name) { ctx.textAlign = 'left'; ctx.fillStyle = s.color;
      ctx.fillRect(PAD.l + 8 + index * 104, PAD.t + 8, 14, 2);
      ctx.fillStyle = '#8fa0bd'; ctx.fillText(s.name, PAD.l + 27 + index * 104, PAD.t + 13); }
    if (time != null) {
      const k = Math.min(s.values.length - 1, Math.round(time * FPS));
      ctx.fillStyle = '#0e1a30'; ctx.beginPath(); ctx.arc(X(k / FPS), Y(s.values[k]), 7, 0, 6.2832); ctx.fill();
      ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(k / FPS), Y(s.values[k]), 5, 0, 6.2832); ctx.fill();
    }
  });
  if (time != null) { ctx.strokeStyle = 'rgba(45,212,191,.7)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(Math.min(time, T)), PAD.t); ctx.lineTo(X(Math.min(time, T)), PAD.t + ph); ctx.stroke(); }
}

/* --------------------------------------------------------------- tab 1 */
const fig1 = buildFigure(document.getElementById('fig'), ARM);
const one = {kind: 'smooth', values: [], feats: null, time: 0, playing: false, manual: true, angle: 0};

function loadPattern() {
  one.values = pattern(...PRESETS[one.kind]);
  one.feats = features(one.values);
  document.getElementById('feat1').innerHTML = '<tr><th>Feature</th><th class="v">Simulated value</th></tr>'
      + NAMES.map(n => `<tr><td>${n}</td><td class="v">${fmt(one.feats[n])}</td></tr>`).join('');
  document.getElementById('note1').textContent = one.kind === 'pause'
      ? 'With a hold at the top there is no single highest point. The pipeline takes the first frame of the highest smoothed angle as the boundary, so the hold is counted as part of lowering.'
      : 'Computed from the simulated trajectory with the same definitions the pipeline uses on real repetitions. These numbers are illustrative, not measurements.';
}

function renderOne() {
  const n = one.values.length;
  const index = Math.min(n - 1, Math.round(one.time * FPS));
  const theta = one.manual ? one.angle : one.values[index];
  const E = poseFigure(fig1, theta), m = measuredAngle(E);
  document.getElementById('angleText').textContent = m.deg.toFixed(1) + '°';
  if (!one.manual) document.getElementById('manual').value = Math.round(theta);

  let phase = 'manual', label = 'Manual position';
  if (!one.manual) {
    const peak = one.feats.peak;
    if (index === 0) { phase = 'start'; label = 'Starting position'; }
    else if (index < peak) { phase = 'raise'; label = 'Raising phase'; }
    else if (theta >= one.feats['Maximum angle'][0] - 0.5) { phase = 'max'; label = 'Maximum elevation'; }
    else { phase = 'lower'; label = index === n - 1 ? 'Back at the start' : 'Lowering phase'; }
  } else if (theta < 0.5) { phase = 'start'; label = 'Starting position'; }
  document.getElementById('phaseText').textContent = label;
  document.querySelectorAll('#phasebar div').forEach(d => d.classList.toggle('on', d.dataset.p === phase));

  const f = v => v.toFixed(1);
  document.getElementById('calc').innerHTML =
      `<b>Shoulder</b> (${f(S[0])}, ${f(S[1])})<br><b>Elbow</b>&nbsp;&nbsp;&nbsp; (${f(E[0])}, ${f(E[1])})<br>` +
      `<b>Hip</b>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; (${f(H[0])}, ${f(H[1])})<br>` +
      `upper arm = (${f(m.a[0])}, ${f(m.a[1])})<br>reference = (${f(m.r[0])}, ${f(m.r[1])})<br>` +
      `dot product = ${m.dot.toFixed(0)}<br>|arm| × |ref| = ${(m.la * m.lr).toFixed(0)}<br>` +
      `cos θ = ${m.cos.toFixed(3)}<br><span class="res">θ = ${m.deg.toFixed(1)}°</span>`;

  drawChart(document.getElementById('chart1'), [{values: one.values, color: ARM}],
            one.manual ? null : one.time, one.feats.peak / FPS);
}

const presetBox = document.getElementById('presets');
[0, 30, 60, 90, 120, 150].forEach(v => {
  const b = document.createElement('button'); b.className = 'b'; b.textContent = v + '°';
  b.onclick = () => { one.playing = false; one.manual = true; one.angle = v;
                      document.getElementById('manual').value = v; syncPlay(); renderOne(); };
  presetBox.appendChild(b);
});
document.getElementById('manual').oninput = e => {
  one.playing = false; one.manual = true; one.angle = +e.target.value; syncPlay(); renderOne(); };
function syncPlay() { document.getElementById('play').textContent = one.playing ? '❚❚ Pause' : '▶ Play'; }
document.getElementById('play').onclick = () => {
  if (!one.playing) {
    if (one.manual || one.time >= (one.values.length - 1) / FPS) one.time = 0;
    one.manual = false; one.playing = true;
  } else one.playing = false;
  syncPlay(); renderOne();
};
document.getElementById('reset').onclick = () => {
  one.playing = false; one.manual = true; one.angle = 0; one.time = 0;
  document.getElementById('manual').value = 0; syncPlay(); renderOne(); };
document.querySelectorAll('input[name=pat]').forEach(r => r.onchange = () => {
  one.kind = r.value; one.time = 0; one.manual = false; one.playing = true;
  loadPattern(); syncPlay(); renderOne(); });

/* --------------------------------------------------------------- tab 2 */
const figA = buildFigure(document.getElementById('figA'), COLOR_A);
const figB = buildFigure(document.getElementById('figB'), COLOR_B);
const two = {time: 0, playing: false, A: null, B: null};
function loadTwo() {
  const read = k => [document.getElementById('pat' + k).value,
                     +document.getElementById('max' + k).value, +document.getElementById('dur' + k).value];
  for (const k of ['A', 'B']) {
    const [kind, max, dur] = read(k);
    document.getElementById('max' + k + 'Text').textContent = max + '°';
    document.getElementById('dur' + k + 'Text').textContent = dur.toFixed(1) + ' s';
    const values = pattern(kind, max, dur);
    two[k] = {values, feats: features(values)};
  }
  document.getElementById('feat2').innerHTML =
      '<tr><th>Feature</th><th class="v">A</th><th class="v">B</th></tr>' +
      NAMES.map(n => `<tr><td>${n}</td><td class="v">${fmt(two.A.feats[n])}</td><td class="v">${fmt(two.B.feats[n])}</td></tr>`).join('');
}
function renderTwo() {
  const at = s => s.values[Math.min(s.values.length - 1, Math.round(two.time * FPS))];
  poseFigure(figA, at(two.A)); poseFigure(figB, at(two.B));
  drawChart(document.getElementById('chart2'),
      [{values: two.A.values, color: COLOR_A, name: 'Movement A'},
       {values: two.B.values, color: COLOR_B, name: 'Movement B'}], two.time, null);
}
['patA', 'patB', 'maxA', 'maxB', 'durA', 'durB'].forEach(id =>
  document.getElementById(id).oninput = () => { two.time = 0; loadTwo(); renderTwo(); });
function syncPlay2() { document.getElementById('play2').textContent = two.playing ? '❚❚ Pause' : '▶ Play both'; }
document.getElementById('play2').onclick = () => {
  const end = Math.max(two.A.values.length, two.B.values.length) / FPS;
  if (!two.playing && two.time >= end - 0.05) two.time = 0;
  two.playing = !two.playing; syncPlay2(); };
document.getElementById('reset2').onclick = () => { two.playing = false; two.time = 0; syncPlay2(); renderTwo(); };

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab').forEach(o => o.classList.toggle('on', o === t));
  document.getElementById('one').style.display = t.dataset.tab === 'one' ? '' : 'none';
  document.getElementById('two').style.display = t.dataset.tab === 'two' ? '' : 'none';
  renderOne(); renderTwo();
});

/* ----------------------------------------------------------- animation */
let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (one.playing) {
    one.time += dt * +document.getElementById('speed').value;
    const end = (one.values.length - 1) / FPS;
    if (one.time >= end) { one.time = end; one.playing = false; syncPlay(); }
    renderOne();
  }
  if (two.playing) {
    two.time += dt;
    const end = (Math.max(two.A.values.length, two.B.values.length) - 1) / FPS;
    if (two.time >= end) { two.time = end; two.playing = false; syncPlay2(); }
    renderTwo();
  }
  requestAnimationFrame(tick);
}
loadPattern(); loadTwo(); renderOne(); renderTwo();
window.addEventListener('resize', () => { renderOne(); renderTwo(); });
window.__sim = {one, two, measuredAngle, armPoints, features, pattern};
requestAnimationFrame(tick);
</script>
"""


def arm_simulation(height=1000):
    st.iframe(HTML, height=height)
