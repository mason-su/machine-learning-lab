/** Weight Explorer: trained parameters, independent of the current handwritten input. */

import { heatmapIndex, drawHeatmap, drawLegend, valueRange } from './heatmap.js';
import { summarize } from './inference.js';

const LAYER_META = {
  hidden1: { rows: 32, cols: 32, mapRows: 28, mapCols: 28, count: 1024, incoming: '784 input pixels' },
  hidden2: { rows: 32, cols: 32, mapRows: 32, mapCols: 32, count: 1024, incoming: '1024 Hidden Layer 1 activations' },
  output: { rows: 1, cols: 10, mapRows: 32, mapCols: 32, count: 10, incoming: '1024 Hidden Layer 2 activations' },
};

export class WeightExplorer {
  constructor(root, model) {
    this.root = root;
    this.model = model;
    this.layerId = 'hidden1';
    this.neuronIndex = 0;
    this.ready = false;
    this.overview = null;
    this.els = {
      layer: root.querySelector('#weight-layer'),
      index: root.querySelector('#weight-index'),
      overview: root.querySelector('#weight-overview'),
      map: root.querySelector('#weight-map'),
      legend: root.querySelector('#weight-legend'),
      legendMin: root.querySelector('#weight-legend-min'),
      legendMax: root.querySelector('#weight-legend-max'),
      stats: root.querySelector('#weight-stats'),
      note: root.querySelector('#weight-map-note'),
    };
    this.els.layer.addEventListener('change', () => {
      this.layerId = this.els.layer.value;
      this.neuronIndex = 0;
      this.els.index.max = String(LAYER_META[this.layerId].count - 1);
      this.els.index.value = '0';
      this.refresh();
    });
    this.els.index.addEventListener('change', () => {
      const meta = LAYER_META[this.layerId];
      const value = Math.max(0, Math.min(meta.count - 1, Number(this.els.index.value) || 0));
      this.selectNeuron(this.layerId, value);
    });
    this.els.overview.addEventListener('click', (event) => {
      const meta = LAYER_META[this.layerId];
      const index = heatmapIndex(this.els.overview, event, meta.rows, meta.cols);
      if (index >= 0) this.selectNeuron(this.layerId, index);
    });
  }

  ensureReady() {
    if (!this.model.loaded) return;
    this.ready = true;
    this.refresh();
  }

  selectNeuron(layerId, neuronIndex) {
    this.layerId = layerId;
    this.neuronIndex = neuronIndex;
    this.els.layer.value = layerId;
    this.els.index.max = String(LAYER_META[layerId].count - 1);
    this.els.index.value = String(neuronIndex);
    this.refresh();
  }

  overviewValues() {
    const layer = this.model.layerById(this.layerId);
    const values = new Float32Array(layer.out);
    for (let n = 0; n < layer.out; n += 1) {
      const weights = this.model.neuronWeights(this.layerId, n);
      values[n] = summarize(weights).l2;
    }
    return values;
  }

  refresh() {
    if (!this.ready || !this.model.loaded) return;
    const meta = LAYER_META[this.layerId];
    this.overview = this.overviewValues();
    const overviewRange = valueRange(this.overview, 'auto');
    drawHeatmap(this.els.overview, this.overview, meta.rows, meta.cols, {
      colormap: 'sequential',
      min: overviewRange.min,
      max: overviewRange.max,
      highlight: this.neuronIndex,
    });

    const weights = this.model.neuronWeights(this.layerId, this.neuronIndex);
    const range = valueRange(weights, 'auto');
    drawHeatmap(this.els.map, weights, meta.mapRows, meta.mapCols, {
      colormap: 'diverging',
      min: range.min,
      max: range.max,
    });
    drawLegend(this.els.legend, { colormap: 'diverging', min: range.min, max: range.max });
    this.els.legendMin.textContent = range.min.toFixed(3);
    this.els.legendMax.textContent = range.max.toFixed(3);

    const stats = summarize(weights);
    const bias = this.model.neuronBias(this.layerId, this.neuronIndex);
    this.els.stats.innerHTML = [
      ['Layer', this.model.layerById(this.layerId).name],
      ['Neuron index', String(this.neuronIndex)],
      ['Incoming weights', meta.incoming],
      ['Bias', bias.toFixed(5)],
      ['Weight min', stats.min.toFixed(5)],
      ['Weight max', stats.max.toFixed(5)],
      ['Weight mean', stats.mean.toFixed(5)],
      ['Weight std', stats.std.toFixed(5)],
      ['Weight L2', stats.l2.toFixed(5)],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');

    this.els.note.textContent = this.layerId === 'hidden1'
      ? 'Each Hidden Layer 1 neuron has 784 incoming weights, shown as a 28×28 map that matches the MNIST pixel layout.'
      : 'The 32×32 layout is only a display grid. These neurons do not have a true two-dimensional spatial structure.';
  }
}
