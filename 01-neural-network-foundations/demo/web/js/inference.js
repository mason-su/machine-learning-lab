/** Browser MLP forward pass using packed float32 weights from the trained checkpoint. */

export const ARCHITECTURE = [
  { id: 'hidden1', name: 'Hidden Layer 1', in: 784, out: 1024, relu: true },
  { id: 'hidden2', name: 'Hidden Layer 2', in: 1024, out: 1024, relu: true },
  { id: 'output', name: 'Output Layer', in: 1024, out: 10, relu: false },
];

function expectedFloats() {
  return ARCHITECTURE.reduce((sum, layer) => sum + layer.in * layer.out + layer.out, 0);
}

function linearForward(layer, input) {
  const pre = new Float32Array(layer.out);
  for (let o = 0; o < layer.out; o += 1) {
    let sum = layer.bias[o];
    const row = o * layer.in;
    for (let i = 0; i < layer.in; i += 1) {
      sum += layer.weight[row + i] * input[i];
    }
    pre[o] = sum;
  }
  return pre;
}

function relu(values) {
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += 1) {
    out[i] = Math.max(0, values[i]);
  }
  return out;
}

export class BrowserMLP {
  constructor() {
    this.layers = null;
    this.loaded = false;
  }

  async load(url, onProgress) {
    onProgress?.('Downloading model weights…');
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Could not load model weights (${response.status}).`);
    }
    const buffer = await response.arrayBuffer();
    const weights = new Float32Array(buffer);
    if (weights.length !== expectedFloats()) {
      throw new Error(`Unexpected weight count: ${weights.length}`);
    }
    let offset = 0;
    this.layers = ARCHITECTURE.map((layer) => {
      const weightCount = layer.in * layer.out;
      const weight = weights.subarray(offset, offset + weightCount);
      offset += weightCount;
      const bias = weights.subarray(offset, offset + layer.out);
      offset += layer.out;
      return { ...layer, weight, bias };
    });
    this.loaded = true;
    onProgress?.('Model ready');
  }

  layerById(layerId) {
    const layer = this.layers?.find((item) => item.id === layerId);
    if (!layer) throw new Error(`Unknown layer: ${layerId}`);
    return layer;
  }

  neuronWeights(layerId, neuronIndex) {
    const layer = this.layerById(layerId);
    if (neuronIndex < 0 || neuronIndex >= layer.out) {
      throw new Error(`Neuron index ${neuronIndex} is out of range for ${layer.name}.`);
    }
    const start = neuronIndex * layer.in;
    return layer.weight.subarray(start, start + layer.in);
  }

  neuronBias(layerId, neuronIndex) {
    return this.layerById(layerId).bias[neuronIndex];
  }

  inspectNeuron(layerId, neuronIndex, previousActivation) {
    const layer = this.layerById(layerId);
    const weights = this.neuronWeights(layerId, neuronIndex);
    const bias = this.neuronBias(layerId, neuronIndex);
    const weighted = new Float32Array(layer.in);
    let sum = 0;
    for (let i = 0; i < layer.in; i += 1) {
      weighted[i] = previousActivation[i] * weights[i];
      sum += weighted[i];
    }
    const pre = sum + bias;
    const post = layer.relu ? Math.max(0, pre) : pre;
    return {
      layerId,
      layerName: layer.name,
      neuronIndex,
      bias,
      weights,
      weighted,
      pre,
      post,
      relu: layer.relu,
    };
  }

  predict(input) {
    if (!this.loaded) {
      throw new Error('The model is not loaded.');
    }
    if (!(input instanceof Float32Array) || input.length !== 784) {
      throw new Error('Expected a 784-dimensional Float32 input.');
    }

    const hidden1Pre = linearForward(this.layers[0], input);
    const hidden1Post = relu(hidden1Pre);
    const hidden2Pre = linearForward(this.layers[1], hidden1Post);
    const hidden2Post = relu(hidden2Pre);
    const logits = linearForward(this.layers[2], hidden2Post);

    for (let i = 0; i < logits.length; i += 1) {
      if (!Number.isFinite(logits[i])) {
        throw new Error('The model produced a non-finite logit.');
      }
    }
    const probabilities = softmax(logits);
    let prediction = 0;
    for (let i = 1; i < probabilities.length; i += 1) {
      if (probabilities[i] > probabilities[prediction]) prediction = i;
    }
    return {
      input,
      hidden1Pre,
      hidden1Post,
      hidden2Pre,
      hidden2Post,
      logits,
      probabilities,
      prediction,
    };
  }
}

export function softmax(logits) {
  let max = logits[0];
  for (let i = 1; i < logits.length; i += 1) {
    if (logits[i] > max) max = logits[i];
  }
  const exp = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    exp[i] = Math.exp(logits[i] - max);
    sum += exp[i];
  }
  if (!Number.isFinite(sum) || sum <= 0) {
    throw new Error('Softmax normalization failed.');
  }
  for (let i = 0; i < exp.length; i += 1) exp[i] /= sum;
  return exp;
}

export function summarize(values) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumSq = 0;
  let active = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    if (value < min) min = value;
    if (value > max) max = value;
    sum += value;
    sumSq += value * value;
    if (value > 0) active += 1;
  }
  const n = values.length || 1;
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  return {
    count: values.length,
    min: values.length ? min : 0,
    max: values.length ? max : 0,
    mean,
    std: Math.sqrt(variance),
    active,
    inactive: values.length - active,
    rate: values.length ? active / values.length : 0,
    l2: Math.sqrt(sumSq),
  };
}

export function histogram(values, bins = 20, min = null, max = null) {
  const stats = summarize(values);
  const lo = min == null ? stats.min : min;
  const hi = max == null ? stats.max : max;
  const counts = new Array(bins).fill(0);
  const span = hi - lo || 1;
  for (let i = 0; i < values.length; i += 1) {
    let idx = Math.floor(((values[i] - lo) / span) * bins);
    if (idx < 0) idx = 0;
    if (idx >= bins) idx = bins - 1;
    counts[idx] += 1;
  }
  return { counts, min: lo, max: hi, bins };
}
