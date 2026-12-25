import {
  INPUT_SIZE,
  LAYER_SPECS,
  colorizeFeatureMap,
  computeStats,
  downsampleTo28x28,
  softmax,
} from "./preprocessing.js";

const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const MODEL_URL = "./model.onnx";
const MAX_UNDO = 20;
const DEFAULT_PROBE =
  "Hover or focus any feature-map tile to inspect activation min, mean, and max.";

const drawCanvas = document.getElementById("draw-canvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("preview-canvas");
const previewCtx = previewCanvas.getContext("2d");
const previewImage = previewCtx.createImageData(INPUT_SIZE, INPUT_SIZE);

const canvasHint = document.getElementById("canvas-hint");
const statusBanner = document.getElementById("status-banner");
const modelNotice = document.getElementById("model-notice");
const brushInput = document.getElementById("brush-size");
const brushValue = document.getElementById("brush-value");
const centerToggle = document.getElementById("center-toggle");
const undoBtn = document.getElementById("undo-btn");
const clearBtn = document.getElementById("clear-btn");
const predDigit = document.getElementById("pred-digit");
const predConf = document.getElementById("pred-conf");
const latencyChip = document.getElementById("latency-chip");
const probList = document.getElementById("prob-bars");
const featureMapsRoot = document.getElementById("feature-maps");
const cmapSelect = document.getElementById("cmap-select");
const scaleSelect = document.getElementById("scale-select");
const probeBar = document.getElementById("probe-bar");
const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
const presetButtons = Array.from(document.querySelectorAll("[data-preset]"));

const state = {
  session: null,
  ready: false,
  modelError: null,
  drawing: false,
  lastPoint: null,
  brushSize: Number(brushInput.value) || 22,
  centerOfMass: centerToggle.checked,
  cmap: cmapSelect.value,
  scaleMode: scaleSelect.value,
  activeLayer: "all",
  undoStack: [],
  rafId: 0,
  inferInFlight: false,
  inferPending: false,
  isEmpty: true,
  lastTensor: new Float32Array(INPUT_SIZE * INPUT_SIZE),
  lastOutputs: null,
  lastStats: new Map(),
  lastPrediction: null,
  lastLatencyMs: null,
};

// Pre-build probability bar rows (0..9).
const probRows = [];
for (let d = 0; d < 10; d++) {
  const li = document.createElement("li");
  li.className = "prob-row";

  const label = document.createElement("span");
  label.className = "prob-label";
  label.textContent = String(d);

  const track = document.createElement("div");
  track.className = "prob-track";

  const fill = document.createElement("div");
  fill.className = "prob-fill";
  track.appendChild(fill);

  const val = document.createElement("span");
  val.className = "prob-val";
  val.textContent = "0.0%";

  li.append(label, track, val);
  probList.appendChild(li);
  probRows.push({ li, fill, val });
}

// Pre-allocate all 96 Conv1-Conv4 tile canvases once to avoid DOM churn while drawing.
const layerViews = new Map();
for (const spec of LAYER_SPECS) {
  const section = document.createElement("section");
  section.className = "layer-section";
  section.dataset.layer = spec.name;

  const head = document.createElement("div");
  head.className = "layer-head";

  const title = document.createElement("h3");
  title.className = "layer-title";
  title.textContent = `${spec.label} \u00b7 ${spec.channels} \u00d7 ${spec.height}\u00d7${spec.width}`;

  const meta = document.createElement("span");
  meta.className = "layer-meta";
  meta.textContent = spec.detail;

  head.append(title, meta);

  const grid = document.createElement("div");
  grid.className = "tile-grid";
  grid.dataset.channels = String(spec.channels);

  const tiles = [];
  for (let ch = 0; ch < spec.channels; ch++) {
    const tile = document.createElement("div");
    tile.className = "fmap-tile";
    tile.tabIndex = 0;
    tile.setAttribute("role", "img");
    tile.setAttribute(
      "aria-label",
      `${spec.label} channel ${ch}, ${spec.height} by ${spec.width}`
    );

    const canvas = document.createElement("canvas");
    canvas.width = spec.width;
    canvas.height = spec.height;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(spec.width, spec.height);

    const badge = document.createElement("span");
    badge.className = "tile-idx";
    badge.textContent = String(ch).padStart(2, "0");

    const showProbe = () => updateProbe(spec, ch);
    tile.addEventListener("mouseenter", showProbe);
    tile.addEventListener("focus", showProbe);

    tile.append(canvas, badge);
    grid.appendChild(tile);
    tiles.push({ canvas, ctx, img });
  }

  section.append(head, grid);
  featureMapsRoot.appendChild(section);
  layerViews.set(spec.name, { spec, section, grid, meta, tiles });
}

function setStatus(text, kind) {
  statusBanner.textContent = text;
  statusBanner.className = `status-pill status-${kind}`;
}

function showNotice(text) {
  if (!text) {
    modelNotice.hidden = true;
    modelNotice.textContent = "";
    return;
  }
  modelNotice.hidden = false;
  modelNotice.textContent = text;
}

function updateProbe(spec, ch) {
  const layerStats = state.lastStats.get(spec.name);
  if (!layerStats || state.isEmpty) {
    probeBar.textContent = `${spec.name} \u00b7 ch ${String(ch).padStart(2, "0")} \u00b7 ${spec.height}x${spec.width} \u00b7 draw a digit to inspect activations`;
    return;
  }
  const s = layerStats.channels[ch];
  probeBar.textContent =
    `${spec.name} \u00b7 ch ${String(ch).padStart(2, "0")} \u00b7 ${spec.height}x${spec.width} \u00b7 ` +
    `min ${s.min.toFixed(3)} \u00b7 mean ${s.mean.toFixed(3)} \u00b7 max ${s.max.toFixed(3)} ` +
    `(layer max ${layerStats.layerMax.toFixed(3)})`;
}

function clearCanvasPixels() {
  drawCtx.fillStyle = "#000000";
  drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
}

function pushUndoSnapshot() {
  const snap = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height);
  state.undoStack.push(snap);
  if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
  undoBtn.disabled = false;
}

function getCanvasPoint(event) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * drawCanvas.width,
    y: ((event.clientY - rect.top) / rect.height) * drawCanvas.height,
  };
}

function configureStroke(width = state.brushSize) {
  drawCtx.strokeStyle = "#ffffff";
  drawCtx.fillStyle = "#ffffff";
  drawCtx.lineWidth = width;
  drawCtx.lineCap = "round";
  drawCtx.lineJoin = "round";
}

function renderPreview(tensor) {
  const data = previewImage.data;
  for (let i = 0, p = 0; i < tensor.length; i++, p += 4) {
    const v = Math.round(tensor[i] * 255);
    data[p] = v;
    data[p + 1] = v;
    data[p + 2] = v;
    data[p + 3] = 255;
  }
  previewCtx.putImageData(previewImage, 0, 0);
}

function resetOutputsUI() {
  predDigit.textContent = "\u2014";
  predConf.textContent = "Waiting for ink";
  latencyChip.textContent = "\u2014 ms";
  state.lastPrediction = null;
  state.lastOutputs = null;
  state.lastStats.clear();
  for (const row of probRows) {
    row.li.classList.remove("is-top");
    row.fill.style.width = "0%";
    row.val.textContent = "0.0%";
  }
  for (const view of layerViews.values()) {
    view.meta.textContent = view.spec.detail;
    for (const tile of view.tiles) {
      tile.ctx.fillStyle = "#000004";
      tile.ctx.fillRect(0, 0, view.spec.width, view.spec.height);
    }
  }
  probeBar.textContent = DEFAULT_PROBE;
}

function renderProbabilities(logits, latencyMs) {
  const probs = softmax(logits);
  let best = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  state.lastPrediction = {
    digit: best,
    confidence: probs[best],
    probabilities: Array.from(probs),
  };
  state.lastLatencyMs = latencyMs;

  predDigit.textContent = String(best);
  predConf.textContent = `${(probs[best] * 100).toFixed(1)}% confidence`;
  latencyChip.textContent = `${latencyMs.toFixed(1)} ms`;

  for (let i = 0; i < 10; i++) {
    const pct = probs[i] * 100;
    const row = probRows[i];
    row.li.classList.toggle("is-top", i === best);
    row.fill.style.width = `${pct.toFixed(2)}%`;
    row.val.textContent = `${pct.toFixed(1)}%`;
  }
}

function renderFeatureMaps() {
  if (!state.lastOutputs || state.isEmpty) return;

  for (const spec of LAYER_SPECS) {
    const tensor = state.lastOutputs[spec.name];
    if (!tensor) continue;
    const view = layerViews.get(spec.name);
    const planeSize = spec.height * spec.width;
    const data = tensor.data;

    let layerMin = Infinity;
    let layerMax = -Infinity;
    const channels = new Array(spec.channels);
    for (let ch = 0; ch < spec.channels; ch++) {
      const s = computeStats(data, ch * planeSize, planeSize);
      channels[ch] = s;
      if (s.min < layerMin) layerMin = s.min;
      if (s.max > layerMax) layerMax = s.max;
    }
    state.lastStats.set(spec.name, { layerMin, layerMax, channels });
    view.meta.textContent = `${spec.detail} \u00b7 max ${layerMax.toFixed(2)}`;

    for (let ch = 0; ch < spec.channels; ch++) {
      const tile = view.tiles[ch];
      const lo = state.scaleMode === "channel" ? channels[ch].min : layerMin;
      const hi = state.scaleMode === "channel" ? channels[ch].max : layerMax;
      colorizeFeatureMap(
        data,
        ch * planeSize,
        planeSize,
        lo,
        hi,
        state.cmap,
        tile.img.data
      );
      tile.ctx.putImageData(tile.img, 0, 0);
    }
  }
}

function updateInputFromCanvas() {
  const rgba = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
  const { tensor, isEmpty } = downsampleTo28x28(
    rgba,
    drawCanvas.width,
    drawCanvas.height,
    { centerOfMass: state.centerOfMass }
  );
  state.isEmpty = isEmpty;
  state.lastTensor = tensor;
  canvasHint.classList.toggle("is-hidden", !isEmpty);
  renderPreview(tensor);

  if (isEmpty) {
    resetOutputsUI();
    return;
  }
  triggerInference();
}

function scheduleUpdate() {
  if (state.rafId) return;
  state.rafId = requestAnimationFrame(() => {
    state.rafId = 0;
    updateInputFromCanvas();
  });
}

async function triggerInference() {
  if (!state.session || state.isEmpty) return;
  if (state.inferInFlight) {
    state.inferPending = true;
    return;
  }

  state.inferInFlight = true;
  state.inferPending = false;
  try {
    const input = new globalThis.ort.Tensor("float32", state.lastTensor, [
      1,
      1,
      INPUT_SIZE,
      INPUT_SIZE,
    ]);
    const t0 = performance.now();
    const results = await state.session.run({ input });
    const elapsed = performance.now() - t0;

    if (!state.isEmpty) {
      state.lastOutputs = results;
      renderProbabilities(results.logits.data, elapsed);
      renderFeatureMaps();
    }
  } catch (err) {
    state.modelError = String(err);
    setStatus("Inference error", "warn");
    showNotice(`Inference failed: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    state.inferInFlight = false;
    if (state.inferPending) {
      state.inferPending = false;
      triggerInference();
    }
  }
}

// Smooth vector preset strokes for quick inspection without drawing.
const PRESETS = {
  "0": (ctx) => {
    ctx.beginPath();
    ctx.ellipse(140, 140, 62, 86, -0.08, 0, Math.PI * 2);
    ctx.stroke();
  },
  "1": (ctx) => {
    ctx.beginPath();
    ctx.moveTo(116, 84);
    ctx.lineTo(148, 56);
    ctx.lineTo(138, 224);
    ctx.stroke();
  },
  "2": (ctx) => {
    ctx.beginPath();
    ctx.moveTo(86, 98);
    ctx.bezierCurveTo(92, 48, 194, 46, 194, 98);
    ctx.bezierCurveTo(194, 142, 118, 178, 84, 218);
    ctx.lineTo(202, 218);
    ctx.stroke();
  },
  "3": (ctx) => {
    ctx.beginPath();
    ctx.moveTo(88, 88);
    ctx.bezierCurveTo(98, 50, 190, 50, 190, 96);
    ctx.bezierCurveTo(190, 126, 158, 138, 126, 138);
    ctx.bezierCurveTo(168, 140, 198, 158, 194, 190);
    ctx.bezierCurveTo(190, 228, 102, 234, 82, 198);
    ctx.stroke();
  },
  "7": (ctx) => {
    ctx.beginPath();
    ctx.moveTo(82, 68);
    ctx.lineTo(202, 68);
    ctx.quadraticCurveTo(162, 136, 126, 224);
    ctx.stroke();
  },
  "8": (ctx) => {
    ctx.beginPath();
    ctx.ellipse(142, 98, 46, 38, -0.06, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(138, 180, 54, 46, 0.04, 0, Math.PI * 2);
    ctx.stroke();
  },
};

function loadPreset(digit) {
  const fn = PRESETS[String(digit)];
  if (!fn) return false;
  pushUndoSnapshot();
  clearCanvasPixels();
  configureStroke(22);
  fn(drawCtx);
  updateInputFromCanvas();
  return true;
}

// Pointer event handlers (mouse, touch, stylus).
drawCanvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  pushUndoSnapshot();
  state.drawing = true;
  drawCanvas.setPointerCapture(event.pointerId);
  const pt = getCanvasPoint(event);
  state.lastPoint = pt;
  configureStroke();
  drawCtx.beginPath();
  drawCtx.arc(pt.x, pt.y, state.brushSize / 2, 0, Math.PI * 2);
  drawCtx.fill();
  scheduleUpdate();
});

drawCanvas.addEventListener("pointermove", (event) => {
  if (!state.drawing) return;
  const pt = getCanvasPoint(event);
  configureStroke();
  drawCtx.beginPath();
  drawCtx.moveTo(state.lastPoint.x, state.lastPoint.y);
  drawCtx.lineTo(pt.x, pt.y);
  drawCtx.stroke();
  state.lastPoint = pt;
  scheduleUpdate();
});

function stopDrawing(event) {
  if (!state.drawing) return;
  state.drawing = false;
  state.lastPoint = null;
  if (event && drawCanvas.hasPointerCapture(event.pointerId)) {
    drawCanvas.releasePointerCapture(event.pointerId);
  }
  updateInputFromCanvas();
}

drawCanvas.addEventListener("pointerup", stopDrawing);
drawCanvas.addEventListener("pointercancel", stopDrawing);

brushInput.addEventListener("input", () => {
  state.brushSize = Number(brushInput.value);
  brushValue.textContent = String(state.brushSize);
});

centerToggle.addEventListener("change", () => {
  state.centerOfMass = centerToggle.checked;
  updateInputFromCanvas();
});

undoBtn.addEventListener("click", () => {
  if (state.undoStack.length === 0) return;
  const prev = state.undoStack.pop();
  drawCtx.putImageData(prev, 0, 0);
  undoBtn.disabled = state.undoStack.length === 0;
  updateInputFromCanvas();
});

clearBtn.addEventListener("click", () => {
  if (!state.isEmpty) pushUndoSnapshot();
  clearCanvasPixels();
  updateInputFromCanvas();
});

for (const btn of presetButtons) {
  btn.addEventListener("click", () => loadPreset(btn.dataset.preset));
}

cmapSelect.addEventListener("change", () => {
  state.cmap = cmapSelect.value;
  renderFeatureMaps();
});

scaleSelect.addEventListener("change", () => {
  state.scaleMode = scaleSelect.value;
  renderFeatureMaps();
});

for (const tab of tabButtons) {
  tab.addEventListener("click", () => {
    const target = tab.dataset.layer;
    state.activeLayer = target;
    for (const other of tabButtons) {
      const active = other === tab;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-selected", String(active));
    }
    for (const [name, view] of layerViews.entries()) {
      const visible = target === "all" || target === name;
      view.section.hidden = !visible;
      view.grid.classList.toggle("is-expanded", target === name);
    }
  });
}

async function initModel() {
  if (!globalThis.ort) {
    state.modelError = "ONNX Runtime Web script did not load.";
    setStatus("Runtime unavailable", "warn");
    showNotice(
      "ONNX Runtime Web could not be loaded (check network access). Drawing and the 28x28 input preview remain active."
    );
    return;
  }

  try {
    globalThis.ort.env.wasm.numThreads = 1;
    globalThis.ort.env.wasm.wasmPaths = ORT_WASM_CDN;

    const resp = await fetch(MODEL_URL);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} fetching ${MODEL_URL}`);
    }
    const bytes = new Uint8Array(await resp.arrayBuffer());
    const sizeKb = (bytes.byteLength / 1024).toFixed(0);

    state.session = await globalThis.ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    state.ready = true;
    setStatus(`Ready \u00b7 WASM \u00b7 ${sizeKb} KB`, "ready");
    showNotice("");

    if (!state.isEmpty) {
      triggerInference();
    }
  } catch (err) {
    state.modelError = err instanceof Error ? err.message : String(err);
    setStatus("Model not loaded", "warn");
    showNotice(
      "Could not load ./model.onnx. Generate it with scripts/export_onnx.py or deploy via the pages.yml workflow. Drawing and the 28x28 preview still work."
    );
  }
}

globalThis.__DIGIT_DEMO__ = Object.freeze({
  get ready() {
    return state.ready;
  },
  get modelError() {
    return state.modelError;
  },
  get isEmpty() {
    return state.isEmpty;
  },
  get lastPrediction() {
    return state.lastPrediction;
  },
  get lastLatencyMs() {
    return state.lastLatencyMs;
  },
  loadPreset,
  clear: () => {
    clearCanvasPixels();
    updateInputFromCanvas();
  },
});

clearCanvasPixels();
resetOutputsUI();
initModel();
