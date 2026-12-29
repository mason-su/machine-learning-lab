/** Canvas heatmaps for activations and weights. Hidden-layer 32×32 layouts are display grids only. */

function clamp01(value) {
  return Math.max(0, Math.min(1, value));
}

export function sequentialColor(t) {
  const x = clamp01(t);
  const r = Math.round(12 + 230 * x);
  const g = Math.round(18 + 170 * x);
  const b = Math.round(28 + 40 * (1 - x));
  return [r, g, b];
}

export function divergingColor(value, scale) {
  const t = scale <= 0 ? 0 : Math.max(-1, Math.min(1, value / scale));
  if (t >= 0) {
    return [
      Math.round(245 - 40 * (1 - t)),
      Math.round(245 - 170 * t),
      Math.round(245 - 190 * t),
    ];
  }
  const u = -t;
  return [
    Math.round(245 - 190 * u),
    Math.round(245 - 150 * u),
    Math.round(245 - 40 * (1 - u)),
  ];
}

export function valueRange(values, mode, fixedMin, fixedMax) {
  if (mode === 'fixed') {
    return { min: fixedMin, max: fixedMax };
  }
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 1 };
  }
  if (min === max) {
    return { min: min - 1e-6, max: max + 1e-6 };
  }
  return { min, max };
}

export function drawHeatmap(canvas, values, rows, cols, options = {}) {
  const {
    colormap = 'sequential',
    min = 0,
    max = 1,
    highlight = -1,
  } = options;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(cols, rows);
  const span = max - min || 1;
  const absScale = Math.max(Math.abs(min), Math.abs(max), 1e-6);
  for (let i = 0; i < rows * cols; i += 1) {
    const value = values ? values[i] : 0;
    const rgb = colormap === 'diverging'
      ? divergingColor(value, absScale)
      : sequentialColor((value - min) / span);
    const p = i * 4;
    image.data[p] = rgb[0];
    image.data[p + 1] = rgb[1];
    image.data[p + 2] = rgb[2];
    image.data[p + 3] = 255;
  }
  canvas.width = cols;
  canvas.height = rows;
  ctx.putImageData(image, 0, 0);
  if (highlight >= 0 && highlight < rows * cols) {
    const x = highlight % cols;
    const y = Math.floor(highlight / cols);
    ctx.strokeStyle = '#f4d27a';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, 1, 1);
  }
}

export function drawLegend(canvas, options = {}) {
  const { colormap = 'sequential', min = 0, max = 1 } = options;
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  const image = ctx.createImageData(width, height);
  const span = max - min || 1;
  const absScale = Math.max(Math.abs(min), Math.abs(max), 1e-6);
  for (let x = 0; x < width; x += 1) {
    const t = x / Math.max(1, width - 1);
    const value = min + t * span;
    const rgb = colormap === 'diverging'
      ? divergingColor(value, absScale)
      : sequentialColor(t);
    for (let y = 0; y < height; y += 1) {
      const p = (y * width + x) * 4;
      image.data[p] = rgb[0];
      image.data[p + 1] = rgb[1];
      image.data[p + 2] = rgb[2];
      image.data[p + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

export function heatmapIndex(canvas, event, rows, cols) {
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor(((event.clientX - rect.left) / rect.width) * cols);
  const y = Math.floor(((event.clientY - rect.top) / rect.height) * rows);
  if (x < 0 || y < 0 || x >= cols || y >= rows) return -1;
  return y * cols + x;
}

export function drawHistogram(canvas, counts) {
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  ctx.fillStyle = '#f7f3ea';
  ctx.fillRect(0, 0, width, height);
  const max = Math.max(1, ...counts);
  const gap = 2;
  const barW = (width - gap * (counts.length + 1)) / counts.length;
  ctx.fillStyle = '#1f4e46';
  counts.forEach((count, index) => {
    const h = (count / max) * (height - 8);
    const x = gap + index * (barW + gap);
    ctx.fillRect(x, height - 4 - h, Math.max(1, barW), h);
  });
}

export function drawBars(container, labels, values, { signed = false, highlight = -1 } = {}) {
  container.innerHTML = '';
  const maxAbs = Math.max(1e-6, ...[...values].map((value) => Math.abs(value)));
  labels.forEach((label, index) => {
    const row = document.createElement('div');
    row.className = 'bar-row' + (highlight === index ? ' is-pred' : '');
    const name = document.createElement('span');
    name.className = 'bar-label';
    name.textContent = String(label);
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    const value = values[index];
    const width = signed ? (Math.abs(value) / maxAbs) * 100 : Math.max(0, value) * 100;
    fill.style.width = `${width.toFixed(2)}%`;
    if (signed && value < 0) fill.style.background = '#3d6f99';
    track.appendChild(fill);
    const text = document.createElement('span');
    text.className = 'bar-value';
    text.textContent = signed ? value.toFixed(2) : `${(value * 100).toFixed(1)}%`;
    row.append(name, track, text);
    container.appendChild(row);
  });
}
