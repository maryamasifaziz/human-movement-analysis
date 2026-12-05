"""
Synchronised movement player (real data).

One self-contained HTML component holding:
  * the real repetition clip ("Original video"),
  * the same frame with the stored MediaPipe skeleton ("Pose estimation"),
  * playback controls and a timeline,
  * the arm-angle trajectory with a cursor.

How the synchronisation works
-----------------------------
The clip's frame 0 is the repetition's first annotated frame and the clip
runs at the source frame rate, so

    row index = round(video time x fps)

Each time the browser presents a video frame, that frame is painted into
both panels, and the skeleton and chart cursor are redrawn for that row.
Nothing is estimated or interpolated: the overlay shows the landmark row
that was extracted from that frame.

Both panels are cropped to the same box around the person so the body is
large enough to see. The crop is a display choice only.
"""

import base64
import json

import streamlit as st

# MediaPipe Pose skeleton, body only (face and finger landmarks omitted).
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
]
RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_HIP = 12, 14, 24
PANEL_ASPECT = 0.8  # width / height of each video panel

TEMPLATE = r"""
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: transparent; color: #e6ebf5;
         font-family: "Source Sans Pro", "Source Sans 3", system-ui, sans-serif; }
  .top { display: grid; gap: 12px;
         grid-template-columns: minmax(0,1fr) minmax(0,1fr) minmax(190px,0.62fr); }
  @media (max-width: 760px) { .top { grid-template-columns: 1fr 1fr; }
                              .side { grid-column: 1 / -1; } }
  .panel { background: #0e1a30; border: 1px solid #1c2c4a;
           border-radius: 12px; padding: 12px; }
  .panel h4 { margin: 0 0 9px 0; font-size: 13px; font-weight: 600;
              display: flex; justify-content: space-between; align-items: center; }
  .panel h4 span { font-size: 10.5px; font-weight: 500; color: #8fa0bd;
                   letter-spacing: .08em; text-transform: uppercase; }
  canvas.view { width: 100%; aspect-ratio: __PANEL_ASPECT__; display: block;
                background: #050b16; border-radius: 8px; }
  video { position: absolute; width: 2px; height: 2px; opacity: 0;
          pointer-events: none; }
  .side { display: flex; flex-direction: column; gap: 10px; }
  .big { background: #0a1426; border: 1px solid #1c2c4a; border-radius: 10px;
         padding: 12px 14px; }
  .big span, .cell span { display: block; font-size: 10.5px; color: #8fa0bd;
         letter-spacing: .08em; text-transform: uppercase; }
  .big b { font-size: 40px; line-height: 1.1; font-weight: 650;
           color: #60a5fa; font-variant-numeric: tabular-nums; }
  .cells { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .cell { background: #0a1426; border: 1px solid #1c2c4a; border-radius: 10px;
          padding: 9px 11px; }
  .cell b { font-size: 17px; font-variant-numeric: tabular-nums; }
  .cell.wide { grid-column: 1 / -1; }
  .key { font-size: 12px; color: #8fa0bd; line-height: 1.7; margin-top: auto; }
  .key i { display: inline-block; width: 22px; height: 0; vertical-align: middle;
           margin-right: 7px; border-top: 3px solid #60a5fa; }
  .key i.dash { border-top-style: dashed; }
  .key i.thin { border-top: 2px solid rgba(230,235,245,.6); }

  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
              margin: 12px 0; font-size: 13px; color: #8fa0bd; }
  button, select { background: #0a1426; color: #e6ebf5;
           border: 1px solid #1c2c4a; border-radius: 8px; height: 34px;
           padding: 0 11px; font-size: 13px; cursor: pointer; font-family: inherit; }
  button:hover, select:hover { border-color: #2dd4bf; }
  button#play { min-width: 92px; background: #2dd4bf; color: #04121a;
                border-color: #2dd4bf; font-weight: 700; }
  button:focus-visible, select:focus-visible, input:focus-visible,
  canvas:focus-visible { outline: 2px solid #2dd4bf; outline-offset: 2px; }
  label { display: inline-flex; gap: 5px; align-items: center; cursor: pointer; }
  input[type=range] { flex: 1 1 200px; accent-color: #2dd4bf; height: 34px; }
  input[type=checkbox] { accent-color: #2dd4bf; }
  #clock { font-variant-numeric: tabular-nums; min-width: 96px; text-align: right; }
  .chartbox { position: relative; width: 100%; height: 250px; }
  #chart { width: 100%; height: 100%; cursor: crosshair; touch-action: none;
           display: block; }
</style>

<video id="video" muted playsinline preload="auto"
       src="data:video/mp4;base64,__VIDEO__"></video>

<div class="top">
  <div class="panel">
    <h4>Original video <span>Recorded</span></h4>
    <canvas class="view" id="raw"></canvas>
  </div>
  <div class="panel">
    <h4>Pose estimation <span>Stored landmarks</span></h4>
    <canvas class="view" id="pose"></canvas>
  </div>
  <div class="panel side">
    <div class="big"><span>Arm angle</span><b id="r-angle">–</b></div>
    <div class="cells">
      <div class="cell wide"><span>Phase</span><b id="r-phase">–</b></div>
      <div class="cell"><span>Video frame</span><b id="r-frame">–</b></div>
      <div class="cell"><span>Time in rep</span><b id="r-time">–</b></div>
    </div>
    <div class="key">
      <div><i></i>Upper arm (shoulder → elbow)</div>
      <div><i class="dash"></i>Reference (shoulder → hip)</div>
      <div><i class="thin"></i>Other detected landmarks</div>
    </div>
  </div>
</div>

<div class="controls">
  <button id="restart" title="Back to start" aria-label="Back to start">⏮</button>
  <button id="back" title="Previous frame">◀ Frame</button>
  <button id="play">▶ Play</button>
  <button id="forward" title="Next frame">Frame ▶</button>
  <select id="speed" aria-label="Playback speed">
    <option value="0.25">0.25×</option>
    <option value="0.5">0.5×</option>
    <option value="1" selected>1.0×</option>
  </select>
  <input type="range" id="seek" min="0" max="__LAST__" value="0" step="1"
         aria-label="Timeline">
  <span id="clock">0.00 / 0.00 s</span>
  <label><input type="checkbox" id="loop" checked> Loop</label>
</div>

<div class="panel">
  <h4>Arm-angle trajectory <span>Click or drag to seek</span></h4>
  <div class="chartbox">
    <canvas id="chart" tabindex="0"
            aria-label="Arm angle over time. Click or drag to move through the repetition."></canvas>
  </div>
</div>

<script>
const D = __DATA__;
const N = D.frames.length;
const video = document.getElementById('video');
const rawCanvas = document.getElementById('raw');
const poseCanvas = document.getElementById('pose');
const chart = document.getElementById('chart');
const playButton = document.getElementById('play');
const seekBar = document.getElementById('seek');
const [CX0, CY0, CX1, CY1] = D.crop;
let current = 0;

function fit(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const box = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(box.width * ratio));
  const h = Math.max(1, Math.round(box.height * ratio));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return [ctx, box.width, box.height];
}

function paintFrame(ctx, w, h, dim) {
  ctx.fillStyle = '#050b16';
  ctx.fillRect(0, 0, w, h);
  if (video.readyState >= 2 && video.videoWidth) {
    const vw = video.videoWidth, vh = video.videoHeight;
    ctx.drawImage(video, CX0 * vw, CY0 * vh, (CX1 - CX0) * vw, (CY1 - CY0) * vh,
                  0, 0, w, h);
    if (dim) { ctx.fillStyle = 'rgba(5,11,22,0.45)'; ctx.fillRect(0, 0, w, h); }
  }
}

function drawViews(i) {
  let [ctx, w, h] = fit(rawCanvas);
  paintFrame(ctx, w, h, false);

  [ctx, w, h] = fit(poseCanvas);
  paintFrame(ctx, w, h, true);
  const lm = D.landmarks[i];
  if (!lm) {
    ctx.fillStyle = '#8fa0bd'; ctx.font = '13px system-ui, sans-serif';
    ctx.fillText('No pose detected in this frame', 12, 22);
    return;
  }
  const P = k => [(lm[k][0] - CX0) / (CX1 - CX0) * w,
                  (lm[k][1] - CY0) / (CY1 - CY0) * h];

  ctx.lineCap = 'round';
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(230,235,245,0.65)';
  for (const [a, b] of D.connections) {
    const [ax, ay] = P(a), [bx, by] = P(b);
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  }
  ctx.fillStyle = 'rgba(230,235,245,0.9)';
  for (let k = 11; k < 33; k++) {
    const [x, y] = P(k);
    ctx.beginPath(); ctx.arc(x, y, 3, 0, 6.2832); ctx.fill();
  }

  // The two vectors the angle is measured between.
  const S = P(D.shoulder), E = P(D.elbow), H = P(D.hip);
  ctx.lineWidth = 4.5;
  ctx.strokeStyle = '#60a5fa';
  ctx.beginPath(); ctx.moveTo(S[0], S[1]); ctx.lineTo(E[0], E[1]); ctx.stroke();
  ctx.setLineDash([7, 6]);
  ctx.beginPath(); ctx.moveTo(S[0], S[1]); ctx.lineTo(H[0], H[1]); ctx.stroke();
  ctx.setLineDash([]);

  const a1 = Math.atan2(H[1] - S[1], H[0] - S[0]);
  const a2 = Math.atan2(E[1] - S[1], E[0] - S[0]);
  let delta = a2 - a1;
  while (delta > Math.PI) delta -= 2 * Math.PI;
  while (delta < -Math.PI) delta += 2 * Math.PI;
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(S[0], S[1], 30, a1, a2, delta < 0); ctx.stroke();

  for (const p of [S, E, H]) {
    ctx.fillStyle = '#050b16';
    ctx.beginPath(); ctx.arc(p[0], p[1], 8, 0, 6.2832); ctx.fill();
    ctx.fillStyle = '#60a5fa';
    ctx.beginPath(); ctx.arc(p[0], p[1], 5.5, 0, 6.2832); ctx.fill();
  }

  const text = D.angle[i].toFixed(0) + '°';
  ctx.font = '600 16px system-ui, sans-serif';
  const tw = ctx.measureText(text).width;
  const mid = a1 + delta / 2;
  const tx = S[0] + Math.cos(mid) * 56 - tw / 2;
  const ty = S[1] + Math.sin(mid) * 56 + 5;
  ctx.fillStyle = 'rgba(5,11,22,0.85)';
  ctx.fillRect(tx - 6, ty - 17, tw + 12, 24);
  ctx.fillStyle = '#e6ebf5';
  ctx.fillText(text, tx, ty);
}

const PAD = {l: 44, r: 16, t: 24, b: 30};
let yMin = Math.floor(Math.min(...D.angle, ...D.smoothed) / 20) * 20;
let yMax = Math.ceil((Math.max(...D.angle, ...D.smoothed) + 6) / 20) * 20;
const minIndex = D.smoothed.indexOf(Math.min(...D.smoothed));

function drawChart(i) {
  const [ctx, w, h] = fit(chart);
  const pw = w - PAD.l - PAD.r, ph = h - PAD.t - PAD.b;
  const X = k => PAD.l + (N > 1 ? k / (N - 1) : 0) * pw;
  const Y = v => PAD.t + (1 - (v - yMin) / (yMax - yMin)) * ph;
  ctx.clearRect(0, 0, w, h);

  // phases
  ctx.fillStyle = 'rgba(96,165,250,0.07)';
  ctx.fillRect(X(0), PAD.t, X(D.peak) - X(0), ph);
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = '#8fa0bd';
  ctx.textAlign = 'center';
  ctx.fillText('RAISING PHASE', (X(0) + X(D.peak)) / 2, PAD.t - 8);
  ctx.fillText('LOWERING PHASE', (X(D.peak) + X(N - 1)) / 2, PAD.t - 8);

  // grid and axes
  ctx.strokeStyle = '#15223c'; ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for (let v = yMin; v <= yMax; v += 20) {
    ctx.beginPath(); ctx.moveTo(PAD.l, Y(v)); ctx.lineTo(w - PAD.r, Y(v)); ctx.stroke();
    ctx.fillText(v + '°', PAD.l - 7, Y(v) + 4);
  }
  ctx.textAlign = 'center';
  const seconds = (N - 1) / D.fps;
  const step = seconds > 6 ? 2 : 1;
  for (let s = 0; s <= seconds; s += step) ctx.fillText(s + ' s', X(s * D.fps), h - 9);

  // peak boundary
  ctx.strokeStyle = '#8fa0bd'; ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(X(D.peak), PAD.t); ctx.lineTo(X(D.peak), PAD.t + ph); ctx.stroke();
  ctx.setLineDash([]);

  // raw angle (thin) and smoothed angle
  const line = (values, style, width) => {
    ctx.strokeStyle = style; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.beginPath();
    values.forEach((v, k) => k ? ctx.lineTo(X(k), Y(v)) : ctx.moveTo(X(k), Y(v)));
    ctx.stroke();
  };
  line(D.angle, 'rgba(143,160,189,0.5)', 1);
  line(D.smoothed, '#60a5fa', 2);

  // maximum and minimum markers
  const mark = (k, label, above) => {
    const x = X(k), y = Y(D.smoothed[k]);
    ctx.fillStyle = '#081120'; ctx.beginPath(); ctx.arc(x, y, 6, 0, 6.2832); ctx.fill();
    ctx.strokeStyle = '#e6ebf5'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(x, y, 4, 0, 6.2832); ctx.stroke();
    ctx.fillStyle = '#e6ebf5'; ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = x > w - 110 ? 'right' : x < PAD.l + 60 ? 'left' : 'center';
    ctx.fillText(label + ' ' + D.smoothed[k].toFixed(1) + '°', x, above ? y - 10 : y + 18);
  };
  mark(D.peak, 'Max', true);
  mark(minIndex, 'Min', false);

  // legend
  ctx.textAlign = 'left'; ctx.fillStyle = '#8fa0bd'; ctx.font = '11px system-ui, sans-serif';
  ctx.fillRect(PAD.l + 8, PAD.t + 10, 14, 1);
  ctx.fillText('raw', PAD.l + 27, PAD.t + 14);
  ctx.fillStyle = '#60a5fa'; ctx.fillRect(PAD.l + 56, PAD.t + 9, 14, 2);
  ctx.fillStyle = '#8fa0bd'; ctx.fillText('smoothed', PAD.l + 75, PAD.t + 14);

  // cursor
  ctx.strokeStyle = '#2dd4bf'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(X(i), PAD.t); ctx.lineTo(X(i), PAD.t + ph); ctx.stroke();
  ctx.fillStyle = '#081120';
  ctx.beginPath(); ctx.arc(X(i), Y(D.smoothed[i]), 7, 0, 6.2832); ctx.fill();
  ctx.fillStyle = '#2dd4bf';
  ctx.beginPath(); ctx.arc(X(i), Y(D.smoothed[i]), 5, 0, 6.2832); ctx.fill();
}

function render(i) {
  current = Math.max(0, Math.min(N - 1, i));
  drawViews(current);
  drawChart(current);
  seekBar.value = current;
  document.getElementById('r-frame').textContent = D.frames[current];
  document.getElementById('r-time').textContent = (current / D.fps).toFixed(2) + ' s';
  document.getElementById('r-angle').textContent = D.smoothed[current].toFixed(1) + '°';
  document.getElementById('r-phase').textContent =
      current < D.peak ? 'Raising' : current === D.peak ? 'Peak' : 'Lowering';
  document.getElementById('clock').textContent =
      (current / D.fps).toFixed(2) + ' / ' + ((N - 1) / D.fps).toFixed(2) + ' s';
  window.__hma = {index: current, frame: D.frames[current], mediaTime: video.currentTime};
}

function seek(i) {
  i = Math.max(0, Math.min(N - 1, i));
  current = i;
  // aim at the middle of the frame so the decoder lands on it
  video.currentTime = (i + 0.5) / D.fps;
}

if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
  const onFrame = (now, meta) => {
    render(Math.round(meta.mediaTime * D.fps));
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  const tick = () => {
    const i = Math.floor(video.currentTime * D.fps + 0.001);
    if (i !== current || !video.paused) render(i);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
video.addEventListener('seeked', () => render(Math.floor(video.currentTime * D.fps + 0.001)));

playButton.onclick = () => {
  if (video.paused) {
    if (video.ended || current >= N - 1) video.currentTime = 0;
    video.play();
  } else {
    video.pause();
  }
};
video.onplay = () => playButton.textContent = '❚❚ Pause';
video.onpause = () => playButton.textContent = '▶ Play';
video.onended = () => {
  if (document.getElementById('loop').checked) { video.currentTime = 0; video.play(); }
};
document.getElementById('restart').onclick = () => { video.pause(); seek(0); };
document.getElementById('back').onclick = () => { video.pause(); seek(current - 1); };
document.getElementById('forward').onclick = () => { video.pause(); seek(current + 1); };
document.getElementById('speed').onchange = e => video.playbackRate = +e.target.value;
seekBar.oninput = e => { video.pause(); seek(+e.target.value); };

let dragging = false;
const chartSeek = e => {
  const box = chart.getBoundingClientRect();
  const fraction = (e.clientX - box.left - PAD.l) / (box.width - PAD.l - PAD.r);
  seek(Math.round(fraction * (N - 1)));
};
chart.onpointerdown = e => { dragging = true; video.pause(); chart.setPointerCapture(e.pointerId); chartSeek(e); };
chart.onpointermove = e => { if (dragging) chartSeek(e); };
chart.onpointerup = () => dragging = false;
chart.onkeydown = e => {
  if (e.key === 'ArrowLeft') { video.pause(); seek(current - 1); }
  if (e.key === 'ArrowRight') { video.pause(); seek(current + 1); }
};

window.addEventListener('resize', () => render(current));
video.addEventListener('loadeddata', () => render(current));
render(0);
</script>
"""


def crop_box(rep_landmarks, width, height, aspect=PANEL_ASPECT, padding=0.14):
    """
    A box around the person for the whole repetition, in normalised
    image coordinates (x0, y0, x1, y1), with the requested pixel aspect.
    """
    body = rep_landmarks.dropna(subset=["x", "y"])
    if body.empty:
        box_height = 1.0
        box_width = min(1.0, aspect * height / width)
        return [0.5 - box_width / 2, 0.0, 0.5 + box_width / 2, 1.0]

    x0, x1 = body["x"].min() * width, body["x"].max() * width
    y0, y1 = body["y"].min() * height, body["y"].max() * height
    centre_x, centre_y = (x0 + x1) / 2, (y0 + y1) / 2
    box_w = (x1 - x0) * (1 + 2 * padding)
    box_h = (y1 - y0) * (1 + 2 * padding)

    if box_w / box_h < aspect:
        box_w = box_h * aspect
    else:
        box_h = box_w / aspect
    if box_h > height:
        box_h, box_w = height, height * aspect
    if box_w > width:
        box_w, box_h = width, width / aspect

    left = min(max(centre_x - box_w / 2, 0), width - box_w)
    top = min(max(centre_y - box_h / 2, 0), height - box_h)
    return [round(left / width, 4), round(top / height, 4),
            round((left + box_w) / width, 4),
            round((top + box_h) / height, 4)]


def movement_player(clip_file, rep_angles, rep_landmarks, peak_frame, fps,
                    video_width, video_height, height=885):
    """
    Render the synchronised player for one repetition.

    clip_file      Path to the repetition clip (frame 0 = first rep frame).
    rep_angles     Frame-angle rows for this repetition.
    rep_landmarks  Landmark rows for this repetition (33 per frame).
    peak_frame     Source frame number of the detected peak.
    """
    rep_angles = rep_angles.sort_values("frame_number")
    frames = rep_angles["frame_number"].astype(int).tolist()

    by_frame = {
        int(frame): group.sort_values("landmark_id")
        for frame, group in rep_landmarks.groupby("frame_number")
    }
    landmark_rows = []
    for frame in frames:
        group = by_frame.get(frame)
        if group is None or len(group) != 33 or group["x"].isna().any():
            landmark_rows.append(None)
        else:
            landmark_rows.append(
                group[["x", "y"]].round(4).to_numpy().tolist()
            )

    payload = {
        "fps": float(fps),
        "frames": frames,
        "angle": rep_angles["arm_angle_degrees"].round(2).tolist(),
        "smoothed": rep_angles["smoothed_angle_degrees"].round(2).tolist(),
        "peak": frames.index(int(peak_frame)) if int(peak_frame) in frames
                else 0,
        "landmarks": landmark_rows,
        "connections": CONNECTIONS,
        "shoulder": RIGHT_SHOULDER,
        "elbow": RIGHT_ELBOW,
        "hip": RIGHT_HIP,
        "crop": crop_box(rep_landmarks, video_width, video_height),
    }

    video = base64.b64encode(clip_file.read_bytes()).decode("ascii")
    html = (
        TEMPLATE
        .replace("__PANEL_ASPECT__", str(PANEL_ASPECT))
        .replace("__LAST__", str(len(frames) - 1))
        .replace("__VIDEO__", video)
        .replace("__DATA__", json.dumps(payload))
    )
    st.iframe(html, height=height)
