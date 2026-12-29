import { DrawingCanvas } from './canvas.js';
import { preprocessImageData } from './preprocessing.js';
import { BrowserMLP } from './inference.js';
import { loadModelConfig } from './model_registry.js';
import { WeightExplorer } from './weight_explorer.js';
import { ActivationExplorer } from './activation_explorer.js';

const els = {
  canvas: document.getElementById('draw-canvas'),
  preview: document.getElementById('preview-canvas'),
  status: document.getElementById('model-status'),
  predictBtn: document.getElementById('predict-btn'),
  clearBtn: document.getElementById('clear-btn'),
  undoBtn: document.getElementById('undo-btn'),
  brush: document.getElementById('brush-size'),
  brushValue: document.getElementById('brush-value'),
  live: document.getElementById('live-toggle'),
  mode: document.getElementById('preprocess-mode'),
  digit: document.getElementById('pred-digit'),
  confidence: document.getElementById('pred-confidence'),
  persistDigit: document.getElementById('persist-digit'),
  persistConfidence: document.getElementById('persist-confidence'),
  bars: document.getElementById('prob-bars'),
  prepTime: document.getElementById('prep-time'),
  fwdTime: document.getElementById('fwd-time'),
  e2eTime: document.getElementById('e2e-time'),
  message: document.getElementById('status-message'),
  meta: document.getElementById('model-meta'),
  tabs: [...document.querySelectorAll('[data-view]')],
  views: {
    recognize: document.getElementById('view-recognize'),
    weights: document.getElementById('view-weights'),
    activations: document.getElementById('view-activations'),
  },
};

const model = new BrowserMLP();
const weightsView = new WeightExplorer(document.getElementById('view-weights'), model);
const activationsView = new ActivationExplorer(document.getElementById('view-activations'), model, {
  onInspect: (layerId, neuronIndex) => weightsView.selectNeuron(layerId, neuronIndex),
});
let config = null;
let requestId = 0;
let liveTimer = 0;
let busy = false;
let currentView = 'recognize';
let latestResult = null;

const board = new DrawingCanvas(els.canvas, {
  onStrokeEnd: () => {
    if (els.live.checked) scheduleLive();
  },
  onChange: () => {
    els.undoBtn.disabled = board.isEmpty();
  },
});

function setMessage(text, kind = 'info') {
  els.message.textContent = text;
  els.message.dataset.kind = kind;
}

function setControlsEnabled(enabled) {
  els.predictBtn.disabled = !enabled;
}

function showView(name) {
  currentView = name;
  Object.entries(els.views).forEach(([key, node]) => {
    node.hidden = key !== name;
  });
  els.tabs.forEach((tab) => {
    const active = tab.dataset.view === name;
    tab.classList.toggle('is-active', active);
    tab.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  if (name === 'weights') weightsView.ensureReady();
  if (name === 'activations') activationsView.render();
  board.resize();
}

function clearPrediction(message) {
  latestResult = null;
  els.digit.textContent = '—';
  els.confidence.textContent = '—';
  els.persistDigit.textContent = '—';
  els.persistConfidence.textContent = '—';
  els.prepTime.textContent = '—';
  els.fwdTime.textContent = '—';
  els.e2eTime.textContent = '—';
  renderBars(null, null);
  drawPreview(null);
  activationsView.clear();
  if (message) setMessage(message, 'empty');
}

function renderBars(probabilities, prediction) {
  els.bars.innerHTML = '';
  for (let digit = 0; digit <= 9; digit += 1) {
    const row = document.createElement('div');
    row.className = 'bar-row' + (prediction === digit ? ' is-pred' : '');
    const label = document.createElement('span');
    label.className = 'bar-label';
    label.textContent = String(digit);
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    const value = probabilities ? probabilities[digit] : 0;
    fill.style.width = `${(value * 100).toFixed(2)}%`;
    track.appendChild(fill);
    const pct = document.createElement('span');
    pct.className = 'bar-value';
    pct.textContent = probabilities ? `${(value * 100).toFixed(1)}%` : '—';
    row.append(label, track, pct);
    els.bars.appendChild(row);
  }
}

function drawPreview(preview) {
  const ctx = els.preview.getContext('2d');
  const scale = els.preview.width / 28;
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, els.preview.width, els.preview.height);
  if (!preview) return;
  const image = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i += 1) {
    const value = Math.max(0, Math.min(255, Math.round(preview[i])));
    image.data[i * 4] = value;
    image.data[i * 4 + 1] = value;
    image.data[i * 4 + 2] = value;
    image.data[i * 4 + 3] = 255;
  }
  const off = document.createElement('canvas');
  off.width = 28;
  off.height = 28;
  off.getContext('2d').putImageData(image, 0, 0);
  ctx.drawImage(off, 0, 0, 28 * scale, 28 * scale);
}

function formatMs(value) {
  return `${value.toFixed(2)} ms`;
}

function scheduleLive() {
  window.clearTimeout(liveTimer);
  liveTimer = window.setTimeout(() => runPrediction('live'), 90);
}

async function runPrediction() {
  if (!model.loaded) {
    setMessage('The model is still loading.', 'error');
    return;
  }
  const current = ++requestId;
  const t0 = performance.now();
  const processed = preprocessImageData(board.imageData(), els.mode.value);
  const t1 = performance.now();
  if (!processed.ok) {
    if (current !== requestId) return;
    clearPrediction(processed.error);
    return;
  }
  drawPreview(processed.preview);
  if (busy) {
    // Keep drawing responsive; the newest requestId still wins when this call finishes.
  }
  busy = true;
  try {
    const t2 = performance.now();
    const result = model.predict(processed.input);
    const t3 = performance.now();
    if (current !== requestId) return;
    latestResult = result;
    els.digit.textContent = String(result.prediction);
    els.confidence.textContent = `${(result.probabilities[result.prediction] * 100).toFixed(1)}%`;
    els.persistDigit.textContent = String(result.prediction);
    els.persistConfidence.textContent = `${(result.probabilities[result.prediction] * 100).toFixed(1)}%`;
    renderBars(result.probabilities, result.prediction);
    els.prepTime.textContent = formatMs(t1 - t0);
    els.fwdTime.textContent = formatMs(t3 - t2);
    els.e2eTime.textContent = formatMs(t3 - t0);
    activationsView.update(result);
    setMessage('Prediction updated from the loaded MLP.', 'ok');
  } catch (error) {
    if (current !== requestId) return;
    clearPrediction(error.message || 'Prediction failed.');
    setMessage(els.message.textContent, 'error');
  } finally {
    busy = false;
  }
}

function fillMetadata(meta) {
  const metrics = meta.metrics || {};
  const val = metrics.validation_accuracy;
  const test = metrics.held_out_test_accuracy;
  const rows = [
    ['Model Name', meta.name],
    ['Architecture', '784 → 1024 ReLU → 1024 ReLU → 10'],
    ['Parameters', meta.parameter_count.toLocaleString('en-US')],
    ['Activation', meta.activation],
    ['Initialization', meta.initialization],
    ['Optimizer', `${meta.optimizer} (momentum ${meta.momentum})`],
    ['Learning Rate', String(meta.learning_rate)],
    ['Batch Size', String(meta.batch_size)],
    ['Training Epochs', String(meta.epochs)],
    ['Random Seed', String(meta.seed)],
    ['Validation Accuracy', val == null ? '—' : `${(val * 100).toFixed(2)}%`],
    ['Held-out Test Accuracy', test == null ? '—' : `${(test * 100).toFixed(2)}%`],
    ['Data Augmentation', meta.data_augmentation],
    ['Checkpoint', `best validation weights, epoch ${meta.checkpoint?.best_epoch ?? '—'}`],
  ];
  els.meta.innerHTML = rows.map(([k, v]) => (
    `<div><dt>${k}</dt><dd>${v}</dd></div>`
  )).join('');
}

async function boot() {
  renderBars(null, null);
  clearPrediction('Loading the trained MLP…');
  setControlsEnabled(false);
  try {
    config = await loadModelConfig('baseline_mlp');
    fillMetadata(config);
    await model.load(config.weights, (text) => {
      els.status.textContent = text;
    });
    els.status.textContent = 'Model loaded';
    els.status.dataset.state = 'ready';
    setControlsEnabled(true);
    if (currentView === 'weights') weightsView.ensureReady();
    setMessage('Draw a digit, then Predict. Live Prediction updates after each stroke.', 'info');
  } catch (error) {
    els.status.textContent = 'Model failed to load';
    els.status.dataset.state = 'error';
    setMessage(error.message || 'Model loading failed.', 'error');
  }
}

els.tabs.forEach((tab) => {
  tab.addEventListener('click', () => showView(tab.dataset.view));
});
els.brush.addEventListener('input', () => {
  board.setBrushSize(els.brush.value);
  els.brushValue.textContent = els.brush.value;
});
els.clearBtn.addEventListener('click', () => {
  requestId += 1;
  board.clear();
  clearPrediction('Canvas cleared.');
});
els.undoBtn.addEventListener('click', () => {
  requestId += 1;
  const undone = board.undo();
  if (!undone) return;
  if (board.isEmpty()) {
    clearPrediction('Canvas cleared.');
    return;
  }
  if (els.live.checked) scheduleLive();
});
els.predictBtn.addEventListener('click', () => runPrediction());
els.mode.addEventListener('change', () => {
  if (els.live.checked && !board.isEmpty()) scheduleLive();
});
els.live.addEventListener('change', () => {
  if (els.live.checked && !board.isEmpty()) scheduleLive();
});

boot();
