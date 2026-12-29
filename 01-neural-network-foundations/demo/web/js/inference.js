/** Browser MLP forward pass using packed float32 weights from the trained checkpoint. */

const ARCHITECTURE = [
  { in: 784, out: 1024 },
  { in: 1024, out: 1024 },
  { in: 1024, out: 10 },
];

function expectedFloats() {
  return ARCHITECTURE.reduce((sum, layer) => sum + layer.in * layer.out + layer.out, 0);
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

  predict(input) {
    if (!this.loaded) {
      throw new Error('The model is not loaded.');
    }
    if (!(input instanceof Float32Array) || input.length !== 784) {
      throw new Error('Expected a 784-dimensional Float32 input.');
    }
    let activation = input;
    this.layers.forEach((layer, index) => {
      const next = new Float32Array(layer.out);
      for (let o = 0; o < layer.out; o += 1) {
        let sum = layer.bias[o];
        const row = o * layer.in;
        for (let i = 0; i < layer.in; i += 1) {
          sum += layer.weight[row + i] * activation[i];
        }
        next[o] = index < this.layers.length - 1 ? Math.max(0, sum) : sum;
      }
      activation = next;
    });
    const logits = activation;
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
    return { logits, probabilities, prediction };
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
