"""Build the MS-Paint-style mask editor covering every sample in
06-29/masks_v1_corrected/manifest.json.

Primary workflow (recommended): run serve_mask_editor.py, which serves this file over
your local network and receives every edit live -- each completed stroke (and each
~1s during a long one) is POSTed to the server and written straight to disk at native
resolution, no download/export step involved. This is what makes it safe to use from
an iPad: the browser is never the only copy of your work.

The file can still be opened standalone (double-click, or via a hosted Artifact link)
with no server -- edits then fall back to browser localStorage and the Download
buttons, which is NOT durable (localStorage can be wiped by a reload/redeploy in a
hosted/embedded context) and should only be used as a last resort.

Editing happens at a downscaled "working resolution" (long edge <= --working-max-dim)
to keep the canvas responsive on a tablet; serve_mask_editor.py upscales back to each
sample's native resolution automatically on every save.

Example:
    python3 06-29/scripts/build_mask_editor.py --out-html 06-29/qc/mask_editor_live.html
    python3 06-29/scripts/serve_mask_editor.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

FLAGGED_DEFAULT = {"kite_2_bc", "lima_1_a1", "goph_fb", "gobi_1_f9", "fifa_1_02", "sumo_1_11", "tuah_2_7f"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the standalone mask editor.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--image-dir", type=Path, default=Path("06-25/dataset_review/img"))
    parser.add_argument("--mask-dir", type=Path, default=Path("06-29/masks_v1_corrected"))
    parser.add_argument("--working-max-dim", type=int, default=1400, help="Long-edge px for the embedded working-resolution images.")
    parser.add_argument("--out-html", type=Path, required=True)
    return parser.parse_args()


def working_size(w: int, h: int, max_dim: int) -> tuple[int, int]:
    scale = min(1.0, max_dim / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def main() -> None:
    args = parse_args()
    root = args.repo_root
    manifest = json.loads((root / args.mask_dir / "manifest.json").read_text())
    manifest.sort(key=lambda m: m["sample_id"])

    samples = []
    for entry in manifest:
        sample_id = entry["sample_id"]
        image_path = root / args.image_dir / f"{sample_id}__fulloct.jpg"
        mask_path = root / args.mask_dir / f"{sample_id}__corrected_mask.png"
        if not image_path.exists() or not mask_path.exists():
            continue

        oct_img = Image.open(image_path).convert("L")
        mask_img = Image.open(mask_path).convert("L")
        full_w, full_h = oct_img.size
        w, h = working_size(full_w, full_h, args.working_max_dim)
        oct_small = oct_img.resize((w, h), Image.Resampling.LANCZOS)
        mask_small = mask_img.resize((w, h), Image.Resampling.NEAREST).point(lambda p: 255 if p > 127 else 0)

        oct_buf = io.BytesIO()
        oct_small.convert("RGB").save(oct_buf, format="JPEG", quality=80)
        oct_uri = "data:image/jpeg;base64," + base64.b64encode(oct_buf.getvalue()).decode("ascii")

        mask_buf = io.BytesIO()
        mask_small.save(mask_buf, format="PNG")
        mask_uri = "data:image/png;base64," + base64.b64encode(mask_buf.getvalue()).decode("ascii")

        samples.append(
            {
                "id": sample_id,
                "source": entry.get("source", ""),
                "flagged": sample_id in FLAGGED_DEFAULT,
                "width": w,
                "height": h,
                "full_width": full_w,
                "full_height": full_h,
                "oct": oct_uri,
                "mask": mask_uri,
            }
        )
        print(f"embedded {sample_id} ({w}x{h}, native {full_w}x{full_h})")

    # A JSON <script> block parsed with JSON.parse() loads far more reliably at this size
    # than embedding the same data as a JS array literal (which forces the full JS parser/
    # tokenizer over tens of MB of text) -- matters especially in constrained contexts like
    # iOS Quick Look's preview sandbox.
    samples_json = json.dumps(samples)
    html = (
        STATIC_HEAD
        + f'<script type="application/json" id="samplesData">{samples_json}</script>'
        + STATIC_TAIL
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html)
    print(f"\nWrote {args.out_html} ({len(samples)} samples, {len(html) / 1e6:.1f} MB)")


STATIC_HEAD = r"""<title>Mask editor</title>
<style>
  html, body { margin: 0; height: 100%; overscroll-behavior: none; }
  .med {
    --surface-1: #fcfcfb; --surface-2: #f9f9f7; --text-primary: #0b0b0b;
    --text-secondary: #52514e; --muted: #898781; --hairline: #e1e0d9;
    --good: #0ca30c; --critical: #d03b3b; --accent: #2a78d6;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--surface-2); color: var(--text-primary);
    margin: 0; height: 100vh; height: 100dvh; width: 100vw;
    display: flex; flex-direction: row; overflow: hidden;
  }
  @media (prefers-color-scheme: dark) {
    .med { --surface-1: #1a1a19; --surface-2: #0d0d0d; --text-primary: #ffffff;
      --text-secondary: #c3c2b7; --muted: #898781; --hairline: #2c2c2a; --accent: #3987e5; }
  }
  .med * { box-sizing: border-box; }

  .med .sidebar { flex: 0 0 230px; width: 230px; overflow-y: auto; background: var(--surface-1);
    border-right: 1px solid var(--hairline); padding: 10px; display: flex; flex-direction: column; gap: 16px; }
  .med .side-section { display: flex; flex-direction: column; gap: 6px; }
  .med .section-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .med .side-row { display: flex; gap: 6px; }
  .med .full-width { width: 100%; }
  .med select { padding: 6px; border: 1px solid var(--hairline); border-radius: 4px; background: var(--surface-2); color: var(--text-primary); font-size: 12px; width: 100%; }
  .med button { background: var(--accent); color: white; border: none; border-radius: 4px; padding: 8px 10px; cursor: pointer; font-size: 12px; }
  .med button.ghost { background: transparent; color: var(--text-primary); border: 1px solid var(--hairline); }
  .med .sample-info { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; font-size: 11px; color: var(--text-secondary); }
  .med .badge { background: var(--muted); color: white; border-radius: 10px; padding: 1px 7px; }
  .med .flag { color: var(--critical); border: 1px solid var(--critical); border-radius: 10px; padding: 1px 7px; }
  .med .res-info { font-size: 10px; color: var(--muted); }
  .med .progress { font-size: 11px; color: var(--text-secondary); }
  .med .segmented { display: flex; border: 1px solid var(--hairline); border-radius: 6px; overflow: hidden; }
  .med .segmented button { flex: 1; background: var(--surface-2); color: var(--text-primary); border-radius: 0; border-right: 1px solid var(--hairline); }
  .med .segmented button:last-child { border-right: none; }
  .med .segmented button.active { background: var(--accent); color: white; }
  .med .zoom-stepper { display: flex; align-items: center; gap: 6px; border: 1px solid var(--hairline); border-radius: 6px; padding: 2px; }
  .med .zoom-stepper button { flex: 0 0 auto; }
  .med .zoom-stepper span { flex: 1; font-size: 12px; text-align: center; color: var(--text-secondary); }
  .med input[type=range] { vertical-align: middle; width: 100%; }
  .med #statusMsg { font-size: 11px; color: var(--good); }
  .med .save-status { font-size: 11px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--hairline); line-height: 1.4; }
  .med .save-status-unknown { color: var(--muted); }
  .med .save-status-ok { color: var(--good); border-color: var(--good); }
  .med .save-status-error { color: var(--critical); border-color: var(--critical); font-weight: 600; }
  .med #downloadLinkHolder a { display: block; font-size: 12px; color: var(--accent); margin-top: 4px; word-break: break-all; }
  .med #infoPanel { display: none; font-size: 11px; color: var(--muted); line-height: 1.5; background: var(--surface-2);
    border: 1px solid var(--hairline); border-radius: 6px; padding: 8px; }
  .med #infoPanel.open { display: block; }
  .med #infoPanel code { color: var(--text-secondary); word-break: break-all; }

  .med .stage { flex: 1 1 auto; position: relative; overflow: hidden; background: #000; touch-action: none; }
  .med #viewCanvas { position: absolute; top: 0; left: 0; transform-origin: 0 0; touch-action: none; display: block; background: #000; }
  .med #brushCursor { position: fixed; border: 2px solid #fff; box-shadow: 0 0 0 1px rgba(0,0,0,0.6); border-radius: 50%;
    pointer-events: none; display: none; z-index: 10; }

  @media (max-width: 780px) {
    .med { flex-direction: column; }
    .med .sidebar { width: 100%; flex: 0 0 auto; max-height: 34vh; border-right: none; border-bottom: 1px solid var(--hairline);
      flex-direction: row; flex-wrap: wrap; }
    .med .side-section { flex: 1 1 150px; }
  }
</style>
<div class="med">
  <div class="sidebar">
    <div class="side-section">
      <div class="section-label">Sample</div>
      <div class="side-row">
        <button id="prevBtn" class="ghost">&larr;</button>
        <button id="nextBtn" class="ghost">&rarr;</button>
      </div>
      <select id="sampleSelect"></select>
      <div class="sample-info">
        <span id="sourceBadge" class="badge"></span>
        <span id="flagBadge" class="flag" style="display:none">flagged</span>
      </div>
      <div class="res-info" id="resInfo"></div>
      <div class="progress" id="progressLabel">0 / 0 edited</div>
    </div>

    <div class="side-section" id="saveStatusSection">
      <div class="section-label">Live save</div>
      <div id="saveStatus" class="save-status save-status-unknown">not connected to a save server yet</div>
    </div>

    <div class="side-section">
      <div class="section-label">Tool</div>
      <div class="segmented" id="toolToggle">
        <button data-tool="brush" class="active" type="button">Add</button>
        <button data-tool="eraser" type="button">Remove</button>
      </div>
      <label style="font-size:11px">size <input type="range" id="brushSize" min="2" max="150" value="28"> <span id="brushSizeLabel">28</span>px</label>
      <div class="side-row">
        <button id="undoBtn" class="ghost full-width" type="button">Undo</button>
        <button id="resetBtn" class="ghost full-width" type="button">Reset</button>
      </div>
    </div>

    <div class="side-section">
      <div class="section-label">View</div>
      <div class="zoom-stepper">
        <button id="zoomOutBtn" class="ghost" type="button">&minus;</button>
        <span id="zoomLabel">100%</span>
        <button id="zoomInBtn" class="ghost" type="button">+</button>
      </div>
      <button id="fitBtn" class="ghost full-width" type="button">Fit to screen</button>
    </div>

    <div class="side-section">
      <div class="section-label">Export</div>
      <button id="downloadCurrentBtn" class="full-width" type="button">Download current (PNG)</button>
      <button id="downloadZipBtn" class="full-width" type="button">Download all edited (ZIP)</button>
      <div id="statusMsg"></div>
      <div id="downloadLinkHolder"></div>
    </div>

    <div class="side-section">
      <button id="infoBtn" class="ghost full-width" type="button">&#9432; Help</button>
      <div id="infoPanel">
        Apple Pencil (or mouse) draws; a finger always pans, and two fingers pinch-zoom &mdash; exactly like a
        normal drawing app, no mode switch. Check the <b>Live save</b> box above the tool section: if it says
        "Connected," every stroke is being written straight to disk on the machine running
        <code>serve_mask_editor.py</code> &mdash; that's the only save you should trust. If it says "No save
        server detected," this page has no server behind it right now and edits exist only in this browser tab;
        use the Download buttons as a manual backup in that case, but treat that as a fallback, not the plan.
      </div>
    </div>
  </div>

  <div class="stage" id="canvasWrap">
    <canvas id="viewCanvas"></canvas>
  </div>
  <div id="brushCursor"></div>
</div>
"""

STATIC_TAIL = r"""
<script>
(function () {
  var TINT = { r: 227, g: 73, b: 72 };
  var samples = [];
  try {
    samples = JSON.parse(document.getElementById('samplesData').textContent);
  } catch (e) {
    document.body.insertAdjacentHTML('afterbegin', '<div style="background:#d03b3b;color:#fff;padding:10px;font-family:sans-serif">Failed to parse embedded sample data: ' + e.message + '</div>');
  }
  var maskDataCache = {};
  var dirty = {};
  var undoStack = [];
  var UNDO_LIMIT = 20;

  var state = { index: 0, tool: 'brush', brushRadius: 28, drawing: false, lastPoint: null };
  var view = { scale: 1, tx: 0, ty: 0 };
  var MIN_SCALE = 0.1, MAX_SCALE = 8;
  var touchPoints = new Map(); // active touch pointers only, for pan/pinch
  var gesture = null;

  function isDrawingPointer(evt) { return evt.pointerType === 'pen' || evt.pointerType === 'mouse'; }
  function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

  var stage = document.getElementById('canvasWrap');
  var viewCanvas = document.getElementById('viewCanvas');
  var viewCtx = viewCanvas.getContext('2d');
  var maskCanvas = document.createElement('canvas');
  var maskCtx = maskCanvas.getContext('2d');
  var octImage = new Image();

  var sampleSelect = document.getElementById('sampleSelect');
  var progressLabel = document.getElementById('progressLabel');
  var sourceBadge = document.getElementById('sourceBadge');
  var flagBadge = document.getElementById('flagBadge');
  var resInfo = document.getElementById('resInfo');
  var brushCursor = document.getElementById('brushCursor');
  var statusMsg = document.getElementById('statusMsg');
  var saveStatus = document.getElementById('saveStatus');
  var zoomLabel = document.getElementById('zoomLabel');

  function applyTransform() {
    viewCanvas.style.transform = 'translate(' + view.tx + 'px,' + view.ty + 'px) scale(' + view.scale + ')';
    zoomLabel.textContent = Math.round(view.scale * 100) + '%';
  }

  function fitToScreen() {
    var sample = samples[state.index];
    var rect = stage.getBoundingClientRect();
    var scale = Math.min(rect.width / sample.width, rect.height / sample.height) * 0.96;
    scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale));
    view.scale = scale;
    view.tx = (rect.width - sample.width * scale) / 2;
    view.ty = (rect.height - sample.height * scale) / 2;
    applyTransform();
  }

  function zoomBy(factor, clientX, clientY) {
    var rect = stage.getBoundingClientRect();
    var ax = clientX != null ? clientX - rect.left : rect.width / 2;
    var ay = clientY != null ? clientY - rect.top : rect.height / 2;
    var newScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, view.scale * factor));
    var ratio = newScale / view.scale;
    view.tx = ax - (ax - view.tx) * ratio;
    view.ty = ay - (ay - view.ty) * ratio;
    view.scale = newScale;
    applyTransform();
  }

  function loadImage(src) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = reject;
      img.src = src;
    });
  }

  function storageKey(id) { return 'maskEditor_' + id; }
  function saveToLocalStorage(id, dataUrl) {
    try { localStorage.setItem(storageKey(id), dataUrl); } catch (e) { /* quota or unavailable */ }
  }
  function loadFromLocalStorage(id) {
    try { return localStorage.getItem(storageKey(id)); } catch (e) { return null; }
  }

  function maskImageToRGBA(img, w, h) {
    var tmp = document.createElement('canvas');
    tmp.width = w; tmp.height = h;
    var tctx = tmp.getContext('2d');
    tctx.drawImage(img, 0, 0, w, h);
    var data = tctx.getImageData(0, 0, w, h);
    var out = tctx.createImageData(w, h);
    for (var i = 0; i < data.data.length; i += 4) {
      if (data.data[i] > 127) {
        out.data[i] = TINT.r; out.data[i + 1] = TINT.g; out.data[i + 2] = TINT.b; out.data[i + 3] = 255;
      } else {
        out.data[i] = 0; out.data[i + 1] = 0; out.data[i + 2] = 0; out.data[i + 3] = 0;
      }
    }
    return out;
  }

  function maskCanvasToBinaryPNGDataURL(canvas) {
    var w = canvas.width, h = canvas.height;
    var data = canvas.getContext('2d').getImageData(0, 0, w, h);
    var out = document.createElement('canvas');
    out.width = w; out.height = h;
    var octx = out.getContext('2d');
    var outData = octx.createImageData(w, h);
    for (var i = 0; i < data.data.length; i += 4) {
      var v = data.data[i + 3] > 127 ? 255 : 0;
      outData.data[i] = v; outData.data[i + 1] = v; outData.data[i + 2] = v; outData.data[i + 3] = 255;
    }
    octx.putImageData(outData, 0, 0);
    return out.toDataURL('image/png');
  }

  function redrawView() {
    viewCtx.clearRect(0, 0, viewCanvas.width, viewCanvas.height);
    viewCtx.globalAlpha = 1;
    viewCtx.globalCompositeOperation = 'source-over';
    viewCtx.drawImage(octImage, 0, 0, viewCanvas.width, viewCanvas.height);
    viewCtx.globalAlpha = 0.5;
    viewCtx.drawImage(maskCanvas, 0, 0);
    viewCtx.globalAlpha = 1;
  }

  function pushUndo() {
    try {
      undoStack.push(maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height));
      if (undoStack.length > UNDO_LIMIT) undoStack.shift();
    } catch (e) {}
  }
  function undo() {
    if (undoStack.length === 0) return;
    maskCtx.putImageData(undoStack.pop(), 0, 0);
    redrawView();
    markDirtyAndPersist();
  }

  // Primary persistence: POST the current mask to a local server (serve_mask_editor.py)
  // running on the same machine as the repo, which writes it straight to disk at native
  // resolution. localStorage is kept only as a secondary, best-effort local cache -- it is
  // NOT trusted as the source of truth, since it's been unreliable in hosted/embedded
  // contexts. saveStatus always reflects the true state of the last save attempt.
  var saveInFlight = {};
  var lastSaveAttemptAt = 0;

  function setSaveStatus(text, kind) {
    saveStatus.textContent = text;
    saveStatus.className = 'save-status save-status-' + kind;
  }

  function saveNow(sampleId) {
    var sample = samples.find(function (s) { return s.id === sampleId; });
    if (!sample || saveInFlight[sampleId]) return;
    var dataUrl = maskCanvasToBinaryPNGDataURL(maskCanvas);
    maskDataCache[sampleId] = dataUrl;
    saveToLocalStorage(sampleId, dataUrl);

    saveInFlight[sampleId] = true;
    setSaveStatus('Saving ' + sampleId + '…', 'unknown');
    fetch('/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_id: sampleId, png: dataUrl }),
    }).then(function (resp) {
      saveInFlight[sampleId] = false;
      if (!resp.ok) {
        setSaveStatus('Save FAILED for ' + sampleId + ' (server returned an error) — edit is only in this browser.', 'error');
        return;
      }
      var savedAt = new Date().toLocaleTimeString();
      setSaveStatus('Saved ' + sampleId + ' to disk at ' + savedAt, 'ok');
    }).catch(function () {
      saveInFlight[sampleId] = false;
      setSaveStatus('No save server reachable — "' + sampleId + '" is only in this browser. Run serve_mask_editor.py.', 'error');
    });
  }

  function markDirtyAndPersist() {
    var sample = samples[state.index];
    dirty[sample.id] = true;
    updateProgress();
    saveNow(sample.id);
  }

  function updateProgress() {
    var count = Object.keys(dirty).filter(function (k) { return dirty[k]; }).length;
    progressLabel.textContent = count + ' / ' + samples.length + ' edited';
  }

  function loadSample(index) {
    state.index = index;
    var sample = samples[index];
    sampleSelect.value = String(index);
    sourceBadge.textContent = sample.source;
    flagBadge.style.display = sample.flagged ? 'inline-block' : 'none';
    resInfo.textContent = 'editing ' + sample.width + '×' + sample.height + ' (native ' + sample.full_width + '×' + sample.full_height + ')';

    viewCanvas.width = sample.width;
    viewCanvas.height = sample.height;
    maskCanvas.width = sample.width;
    maskCanvas.height = sample.height;
    undoStack = [];
    touchPoints.clear();
    gesture = null;
    state.drawing = false;

    var cached = maskDataCache[sample.id] || loadFromLocalStorage(sample.id);
    var octPromise = loadImage(sample.oct).then(function (img) { octImage = img; });
    var maskPromise = loadImage(cached || sample.mask).then(function (img) {
      maskCtx.putImageData(maskImageToRGBA(img, sample.width, sample.height), 0, 0);
    });
    Promise.all([octPromise, maskPromise]).then(function () {
      redrawView();
      fitToScreen();
    });
  }

  function canvasPoint(evt) {
    var rect = viewCanvas.getBoundingClientRect();
    return {
      x: (evt.clientX - rect.left) * (viewCanvas.width / rect.width),
      y: (evt.clientY - rect.top) * (viewCanvas.height / rect.height),
    };
  }

  function strokeAt(p0, p1) {
    maskCtx.lineWidth = state.brushRadius * 2;
    maskCtx.lineCap = 'round';
    maskCtx.lineJoin = 'round';
    if (state.tool === 'brush') {
      maskCtx.globalCompositeOperation = 'source-over';
      maskCtx.strokeStyle = 'rgba(' + TINT.r + ',' + TINT.g + ',' + TINT.b + ',1)';
    } else {
      maskCtx.globalCompositeOperation = 'destination-out';
      maskCtx.strokeStyle = 'rgba(0,0,0,1)';
    }
    maskCtx.beginPath();
    maskCtx.moveTo(p0.x, p0.y);
    maskCtx.lineTo(p1.x, p1.y);
    maskCtx.stroke();
    maskCtx.globalCompositeOperation = 'source-over';
  }

  // Drawing (pencil/mouse) and panning/pinch-zoom (finger) are fully separate gesture paths,
  // both attached to the stage so a stroke or a pan can start anywhere in the viewport, not
  // just precisely on the (possibly zoomed-out) canvas pixels.
  stage.addEventListener('pointerdown', function (evt) {
    if (isDrawingPointer(evt)) {
      if (touchPoints.size > 0) return; // a touch gesture owns the stage right now; ignore stray pen/mouse
      evt.preventDefault();
      try { stage.setPointerCapture(evt.pointerId); } catch (e) {}
      pushUndo();
      var p = canvasPoint(evt);
      state.drawing = true;
      state.lastPoint = p;
      strokeAt(p, p);
      redrawView();
      return;
    }
    evt.preventDefault();
    try { stage.setPointerCapture(evt.pointerId); } catch (e) {}
    touchPoints.set(evt.pointerId, { x: evt.clientX, y: evt.clientY });
    if (touchPoints.size === 1) {
      var pt = touchPoints.values().next().value;
      gesture = { mode: 'pan', lastX: pt.x, lastY: pt.y };
    } else if (touchPoints.size === 2) {
      var pts = Array.from(touchPoints.values());
      gesture = {
        mode: 'pinch', startDist: dist(pts[0], pts[1]), startScale: view.scale,
        startMidX: (pts[0].x + pts[1].x) / 2, startMidY: (pts[0].y + pts[1].y) / 2,
        startTx: view.tx, startTy: view.ty,
      };
    }
  });

  stage.addEventListener('pointermove', function (evt) {
    if (isDrawingPointer(evt)) {
      var rect = viewCanvas.getBoundingClientRect();
      var dispRadius = state.brushRadius * (rect.width / viewCanvas.width);
      brushCursor.style.display = 'block';
      brushCursor.style.width = (dispRadius * 2) + 'px';
      brushCursor.style.height = (dispRadius * 2) + 'px';
      brushCursor.style.left = (evt.clientX - dispRadius) + 'px';
      brushCursor.style.top = (evt.clientY - dispRadius) + 'px';
      if (state.drawing) {
        evt.preventDefault();
        var p = canvasPoint(evt);
        strokeAt(state.lastPoint, p);
        state.lastPoint = p;
        redrawView();
        // Save periodically *during* a long stroke too, not only when the pencil lifts --
        // "at every move" in spirit without POSTing a full PNG on literally every pixel.
        var now = Date.now();
        if (now - lastSaveAttemptAt > 1000) {
          lastSaveAttemptAt = now;
          dirty[samples[state.index].id] = true;
          updateProgress();
          saveNow(samples[state.index].id);
        }
      }
      return;
    }
    brushCursor.style.display = 'none';
    if (!touchPoints.has(evt.pointerId)) return;
    evt.preventDefault();
    touchPoints.set(evt.pointerId, { x: evt.clientX, y: evt.clientY });
    if (!gesture) return;
    if (gesture.mode === 'pan' && touchPoints.size === 1) {
      var pt = touchPoints.values().next().value;
      view.tx += pt.x - gesture.lastX;
      view.ty += pt.y - gesture.lastY;
      gesture.lastX = pt.x; gesture.lastY = pt.y;
      applyTransform();
    } else if (gesture.mode === 'pinch' && touchPoints.size === 2) {
      var pts2 = Array.from(touchPoints.values());
      var ratio = dist(pts2[0], pts2[1]) / gesture.startDist;
      var newScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, gesture.startScale * ratio));
      var scaleRatio = newScale / gesture.startScale;
      view.tx = gesture.startMidX - (gesture.startMidX - gesture.startTx) * scaleRatio;
      view.ty = gesture.startMidY - (gesture.startMidY - gesture.startTy) * scaleRatio;
      view.scale = newScale;
      applyTransform();
    }
  });

  function endStroke(evt) {
    if (isDrawingPointer(evt)) {
      if (!state.drawing) return;
      state.drawing = false;
      try { stage.releasePointerCapture(evt.pointerId); } catch (e) {}
      markDirtyAndPersist();
      return;
    }
    touchPoints.delete(evt.pointerId);
    try { stage.releasePointerCapture(evt.pointerId); } catch (e) {}
    if (touchPoints.size === 0) {
      gesture = null;
    } else if (touchPoints.size === 1) {
      var pt = touchPoints.values().next().value;
      gesture = { mode: 'pan', lastX: pt.x, lastY: pt.y };
    }
  }
  stage.addEventListener('pointerup', endStroke);
  stage.addEventListener('pointercancel', endStroke);
  stage.addEventListener('pointerleave', function (evt) { if (isDrawingPointer(evt)) brushCursor.style.display = 'none'; });
  stage.addEventListener('wheel', function (evt) {
    evt.preventDefault();
    zoomBy(evt.deltaY < 0 ? 1.1 : 0.9, evt.clientX, evt.clientY);
  }, { passive: false });

  document.querySelectorAll('#toolToggle button').forEach(function (btn) {
    btn.addEventListener('click', function () {
      state.tool = btn.getAttribute('data-tool');
      document.querySelectorAll('#toolToggle button').forEach(function (b) { b.classList.toggle('active', b === btn); });
    });
  });
  document.getElementById('brushSize').addEventListener('input', function (e) {
    state.brushRadius = parseInt(e.target.value, 10);
    document.getElementById('brushSizeLabel').textContent = state.brushRadius;
  });

  document.getElementById('zoomOutBtn').addEventListener('click', function () { zoomBy(1 / 1.25); });
  document.getElementById('zoomInBtn').addEventListener('click', function () { zoomBy(1.25); });
  document.getElementById('fitBtn').addEventListener('click', fitToScreen);

  document.getElementById('infoBtn').addEventListener('click', function () {
    document.getElementById('infoPanel').classList.toggle('open');
  });

  document.getElementById('undoBtn').addEventListener('click', undo);
  document.getElementById('resetBtn').addEventListener('click', function () {
    var sample = samples[state.index];
    pushUndo();
    loadImage(sample.mask).then(function (img) {
      maskCtx.putImageData(maskImageToRGBA(img, sample.width, sample.height), 0, 0);
      redrawView();
      dirty[sample.id] = false;
      delete maskDataCache[sample.id];
      try { localStorage.removeItem(storageKey(sample.id)); } catch (e) {}
      updateProgress();
    });
  });

  samples.forEach(function (s, i) {
    var opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = (s.flagged ? '⚑ ' : '') + s.id + '  [' + s.source + ']';
    sampleSelect.appendChild(opt);
  });
  sampleSelect.addEventListener('change', function () { loadSample(parseInt(sampleSelect.value, 10)); });
  document.getElementById('prevBtn').addEventListener('click', function () { loadSample((state.index - 1 + samples.length) % samples.length); });
  document.getElementById('nextBtn').addEventListener('click', function () { loadSample((state.index + 1) % samples.length); });

  var lastDownloadUrl = null;
  function triggerDownload(blob, filename) {
    if (lastDownloadUrl) { try { URL.revokeObjectURL(lastDownloadUrl); } catch (e) {} }
    var url = URL.createObjectURL(blob);
    lastDownloadUrl = url;

    // Script-triggered clicks can be silently blocked in an embedded/sandboxed preview (e.g. an
    // Artifact iframe), even when a genuine tap on the same link works fine. Try the automatic
    // click, but also leave a real, visible link behind so there's always a manual fallback.
    var a = document.createElement('a');
    a.href = url; a.download = filename;
    document.body.appendChild(a);
    try { a.click(); } catch (e) {}
    a.remove();

    var holder = document.getElementById('downloadLinkHolder');
    holder.innerHTML = '';
    var visibleLink = document.createElement('a');
    visibleLink.href = url;
    visibleLink.download = filename;
    visibleLink.target = '_blank';
    visibleLink.rel = 'noopener';
    visibleLink.textContent = 'Didn’t download? Tap here: ' + filename;
    holder.appendChild(visibleLink);
  }
  function dataUrlToBytes(dataUrl) {
    var byteString = atob(dataUrl.split(',')[1]);
    var bytes = new Uint8Array(byteString.length);
    for (var i = 0; i < byteString.length; i++) bytes[i] = byteString.charCodeAt(i);
    return bytes;
  }

  document.getElementById('downloadCurrentBtn').addEventListener('click', function () {
    var sample = samples[state.index];
    var bytes = dataUrlToBytes(maskCanvasToBinaryPNGDataURL(maskCanvas));
    triggerDownload(new Blob([bytes], { type: 'image/png' }), sample.id + '__corrected_mask.png');
    statusMsg.textContent = 'Downloaded ' + sample.id + '.';
  });

  var CRC_TABLE = (function () {
    var table = [];
    for (var n = 0; n < 256; n++) {
      var c = n;
      for (var k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
      table[n] = c >>> 0;
    }
    return table;
  })();
  function crc32(bytes) {
    var crc = 0xFFFFFFFF;
    for (var i = 0; i < bytes.length; i++) crc = (crc >>> 8) ^ CRC_TABLE[(crc ^ bytes[i]) & 0xFF];
    return (crc ^ 0xFFFFFFFF) >>> 0;
  }
  function u16(n) { return [n & 0xFF, (n >>> 8) & 0xFF]; }
  function u32(n) { return [n & 0xFF, (n >>> 8) & 0xFF, (n >>> 16) & 0xFF, (n >>> 24) & 0xFF]; }
  function dosDateTime() {
    var d = new Date();
    return {
      time: ((d.getHours() & 0x1F) << 11) | ((d.getMinutes() & 0x3F) << 5) | (Math.floor(d.getSeconds() / 2) & 0x1F),
      date: (((d.getFullYear() - 1980) & 0x7F) << 9) | (((d.getMonth() + 1) & 0xF) << 5) | (d.getDate() & 0x1F),
    };
  }
  function buildZip(files) {
    var dt = dosDateTime();
    var localParts = [];
    var centralParts = [];
    var offset = 0;
    files.forEach(function (f) {
      var nameBytes = new TextEncoder().encode(f.name);
      var crc = crc32(f.data);
      var localHeaderBytes = new Uint8Array([].concat(
        u32(0x04034b50), u16(20), u16(0), u16(0), u16(dt.time), u16(dt.date),
        u32(crc), u32(f.data.length), u32(f.data.length), u16(nameBytes.length), u16(0)
      ));
      localParts.push(localHeaderBytes, nameBytes, f.data);

      centralParts.push(new Uint8Array([].concat(
        u32(0x02014b50), u16(20), u16(20), u16(0), u16(0), u16(dt.time), u16(dt.date),
        u32(crc), u32(f.data.length), u32(f.data.length), u16(nameBytes.length), u16(0), u16(0),
        u16(0), u16(0), u32(0), u32(offset)
      )), nameBytes);

      offset += localHeaderBytes.length + nameBytes.length + f.data.length;
    });
    var centralSize = centralParts.reduce(function (sum, part) { return sum + part.length; }, 0);
    var endRecord = new Uint8Array([].concat(
      u32(0x06054b50), u16(0), u16(0), u16(files.length), u16(files.length), u32(centralSize), u32(offset), u16(0)
    ));
    var allParts = localParts.concat(centralParts, [endRecord]);
    var total = allParts.reduce(function (sum, part) { return sum + part.length; }, 0);
    var result = new Uint8Array(total);
    var pos = 0;
    allParts.forEach(function (part) { result.set(part, pos); pos += part.length; });
    return result;
  }

  document.getElementById('downloadZipBtn').addEventListener('click', function () {
    var editedIds = Object.keys(dirty).filter(function (k) { return dirty[k]; });
    if (editedIds.length === 0) {
      statusMsg.textContent = 'No edits yet — nothing to export.';
      return;
    }
    var files = editedIds.map(function (id) {
      return { name: id + '__corrected_mask.png', data: dataUrlToBytes(maskDataCache[id] || loadFromLocalStorage(id)) };
    });
    triggerDownload(new Blob([buildZip(files)], { type: 'application/zip' }), 'edited_masks.zip');
    statusMsg.textContent = 'Downloaded ' + files.length + ' edited mask(s) as ZIP.';
  });

  function checkServerConnection() {
    fetch('/ping', { cache: 'no-store' }).then(function (resp) {
      if (resp.ok) {
        setSaveStatus('Connected to save server — edits write straight to disk.', 'ok');
      } else {
        setSaveStatus('No save server detected — edits will ONLY exist in this browser tab. Run serve_mask_editor.py.', 'error');
      }
    }).catch(function () {
      setSaveStatus('No save server detected — edits will ONLY exist in this browser tab. Run serve_mask_editor.py.', 'error');
    });
  }

  loadSample(0);
  updateProgress();
  checkServerConnection();
  setInterval(checkServerConnection, 10000);
})();
</script>
"""

if __name__ == "__main__":
    main()
