/** Activation Explorer: layer responses for the current handwritten input. */

import {
  drawBars,
  drawHeatmap,
  drawHistogram,
  drawLegend,
  heatmapIndex,
  valueRange,
} from './heatmap.js';
import { histogram, summarize } from './inference.js';

export class ActivationExplorer {
  constructor(root, model, { onInspect } = {}) {
    this.root = root;
    this.model = model;
    this.onInspect = onInspect;
    this.result = null;
    this.selected = { layerId: 'hidden1', neuronIndex: 0 };
    this.els = {
      mode: root.querySelector('#activation-mode'),
      scale: root.querySelector('#activation-scale'),
      fixedMin: root.querySelector('#activation-fixed-min'),
      fixedMax: root.querySelector('#activation-fixed-max'),
      input: root.querySelector('#act-input'),
      hidden1: root.querySelector('#act-hidden1'),
      hidden2: root.querySelector('#act-hidden2'),
      legend: root.querySelector('#act-legend'),
      legendMin: root.querySelector('#act-legend-min'),
      legendMax: root.querySelector('#act-legend-max'),
      logits: root.querySelector('#act-logits'),
      softmax: root.querySelector('#act-softmax'),
      stats1: root.querySelector('#act-stats-h1'),
      stats2: root.querySelector('#act-stats-h2'),
      hist1: root.querySelector('#act-hist-h1'),
      hist2: root.querySelector('#act-hist-h2'),
      inspect: root.querySelector('#act-inspect'),
      inputMap: root.querySelector('#act-inspect-input'),
      weightMap: root.querySelector('#act-inspect-weights'),
      weightedMap: root.querySelector('#act-inspect-weighted'),
      empty: root.querySelector('#act-empty'),
    };
    ['mode', 'scale', 'fixedMin', 'fixedMax'].forEach((key) => {
      this.els[key].addEventListener('change', () => this.render());
      this.els[key].addEventListener('input', () => this.render());
    });
    this.els.hidden1.addEventListener('click', (event) => this._clickHidden(event, 'hidden1', this.els.hidden1));
    this.els.hidden2.addEventListener('click', (event) => this._clickHidden(event, 'hidden2', this.els.hidden2));
  }

  _clickHidden(event, layerId, canvas) {
    const index = heatmapIndex(canvas, event, 32, 32);
    if (index < 0 || !this.result) return;
    this.selected = { layerId, neuronIndex: index };
    this.render();
    this.onInspect?.(layerId, index);
  }

  clear() {
    this.result = null;
    this.render();
  }

  update(result) {
    this.result = result;
    this.render();
  }

  _displayValues(pre, post) {
    return this.els.mode.value === 'pre' ? pre : post;
  }

  _scaleFor(values, colormap) {
    if (this.els.scale.value === 'fixed') {
      const min = Number(this.els.fixedMin.value);
      const max = Number(this.els.fixedMax.value);
      if (Number.isFinite(min) && Number.isFinite(max) && min < max) {
        return { min, max, colormap };
      }
    }
    const range = valueRange(values, 'auto');
    if (colormap === 'diverging') {
      const scale = Math.max(Math.abs(range.min), Math.abs(range.max), 1e-6);
      return { min: -scale, max: scale, colormap };
    }
    return { ...range, colormap };
  }

  _fillStats(target, histCanvas, post) {
    const stats = summarize(post);
    target.innerHTML = [
      ['Total neurons', String(stats.count)],
      ['Active neurons', String(stats.active)],
      ['Inactive neurons', String(stats.inactive)],
      ['Activation rate', `${(stats.rate * 100).toFixed(1)}%`],
      ['Mean activation', stats.mean.toFixed(4)],
      ['Maximum activation', stats.max.toFixed(4)],
      ['Standard deviation', stats.std.toFixed(4)],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
    drawHistogram(histCanvas, histogram(post, 20, 0, Math.max(stats.max, 1e-6)).counts);
  }

  render() {
    const empty = !this.result;
    this.els.empty.hidden = !empty;
    if (empty) {
      drawHeatmap(this.els.input, null, 28, 28);
      drawHeatmap(this.els.hidden1, null, 32, 32);
      drawHeatmap(this.els.hidden2, null, 32, 32);
      drawBars(this.els.logits, [...Array(10).keys()], new Float32Array(10), { signed: true });
      drawBars(this.els.softmax, [...Array(10).keys()], new Float32Array(10));
      this.els.stats1.innerHTML = '';
      this.els.stats2.innerHTML = '';
      this.els.inspect.innerHTML = '<p class="hint">Draw a digit to inspect live activations.</p>';
      return;
    }

    const preMode = this.els.mode.value === 'pre';
    const colormap = preMode ? 'diverging' : 'sequential';
    const h1 = this._displayValues(this.result.hidden1Pre, this.result.hidden1Post);
    const h2 = this._displayValues(this.result.hidden2Pre, this.result.hidden2Post);
    const scale1 = this._scaleFor(h1, colormap);
    const scale2 = this._scaleFor(h2, colormap);
    const legendScale = this.els.scale.value === 'fixed' ? scale1 : {
      min: Math.min(scale1.min, scale2.min),
      max: Math.max(scale1.max, scale2.max),
      colormap,
    };
    drawHeatmap(this.els.input, this.result.input, 28, 28, {
      colormap: 'sequential',
      min: 0,
      max: 1,
    });
    drawHeatmap(this.els.hidden1, h1, 32, 32, {
      colormap,
      min: scale1.min,
      max: scale1.max,
      highlight: this.selected.layerId === 'hidden1' ? this.selected.neuronIndex : -1,
    });
    drawHeatmap(this.els.hidden2, h2, 32, 32, {
      colormap,
      min: scale2.min,
      max: scale2.max,
      highlight: this.selected.layerId === 'hidden2' ? this.selected.neuronIndex : -1,
    });
    drawLegend(this.els.legend, legendScale);
    this.els.legendMin.textContent = legendScale.min.toFixed(3);
    this.els.legendMax.textContent = legendScale.max.toFixed(3);

    drawBars(this.els.logits, [...Array(10).keys()], this.result.logits, {
      signed: true,
      highlight: this.result.prediction,
    });
    drawBars(this.els.softmax, [...Array(10).keys()], this.result.probabilities, {
      highlight: this.result.prediction,
    });
    this._fillStats(this.els.stats1, this.els.hist1, this.result.hidden1Post);
    this._fillStats(this.els.stats2, this.els.hist2, this.result.hidden2Post);
    this._renderInspector();
  }

  _previousActivation(layerId) {
    if (layerId === 'hidden1') return this.result.input;
    if (layerId === 'hidden2') return this.result.hidden1Post;
    return this.result.hidden2Post;
  }

  _renderInspector() {
    const { layerId, neuronIndex } = this.selected;
    const info = this.model.inspectNeuron(layerId, neuronIndex, this._previousActivation(layerId));
    const expectedPre = layerId === 'hidden1'
      ? this.result.hidden1Pre[neuronIndex]
      : this.result.hidden2Pre[neuronIndex];
    const expectedPost = layerId === 'hidden1'
      ? this.result.hidden1Post[neuronIndex]
      : this.result.hidden2Post[neuronIndex];
    this.els.inspect.innerHTML = [
      ['Layer', info.layerName],
      ['Neuron index', String(info.neuronIndex)],
      ['Pre-activation z', info.pre.toFixed(5)],
      ['Post-activation a', info.post.toFixed(5)],
      ['Bias', info.bias.toFixed(5)],
      ['Forward-pass z', expectedPre.toFixed(5)],
      ['Forward-pass a', expectedPost.toFixed(5)],
      ['|z difference|', Math.abs(info.pre - expectedPre).toExponential(2)],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');

    drawHeatmap(this.els.inputMap, this.result.input, 28, 28, { colormap: 'sequential', min: 0, max: 1 });
    if (layerId === 'hidden1') {
      const wRange = valueRange(info.weights, 'auto');
      const zRange = valueRange(info.weighted, 'auto');
      drawHeatmap(this.els.weightMap, info.weights, 28, 28, {
        colormap: 'diverging', min: wRange.min, max: wRange.max,
      });
      drawHeatmap(this.els.weightedMap, info.weighted, 28, 28, {
        colormap: 'diverging', min: zRange.min, max: zRange.max,
      });
    } else {
      const wRange = valueRange(info.weights, 'auto');
      const zRange = valueRange(info.weighted, 'auto');
      drawHeatmap(this.els.weightMap, info.weights, 32, 32, {
        colormap: 'diverging', min: wRange.min, max: wRange.max,
      });
      drawHeatmap(this.els.weightedMap, info.weighted, 32, 32, {
        colormap: 'diverging', min: zRange.min, max: zRange.max,
      });
    }
  }
}
