import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { BrowserMLP } from '../web/js/inference.js';
import { preprocessGray, rgbaToGray } from '../web/js/preprocessing.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const samples = JSON.parse(readFileSync(join(root, 'results', 'consistency_samples.json'), 'utf8'));
const weights = readFileSync(join(root, 'web', 'models', 'baseline_mlp.weights.bin'));

const model = new BrowserMLP();
model.load = async function loadFromDisk() {
  const buffer = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);
  const packed = new Float32Array(buffer);
  const architecture = [
    { id: 'hidden1', name: 'Hidden Layer 1', in: 784, out: 1024, relu: true },
    { id: 'hidden2', name: 'Hidden Layer 2', in: 1024, out: 1024, relu: true },
    { id: 'output', name: 'Output Layer', in: 1024, out: 10, relu: false },
  ];
  let offset = 0;
  this.layers = architecture.map((layer) => {
    const weightCount = layer.in * layer.out;
    const weight = packed.subarray(offset, offset + weightCount);
    offset += weightCount;
    const bias = packed.subarray(offset, offset + layer.out);
    offset += layer.out;
    return { ...layer, weight, bias };
  });
  this.loaded = true;
};
await model.load();

let maxDelta = 0;
for (const sample of samples) {
  const input = Float32Array.from(sample.input);
  const result = model.predict(input);
  for (let i = 0; i < 10; i += 1) {
    maxDelta = Math.max(maxDelta, Math.abs(result.logits[i] - sample.logits[i]));
  }
  if (result.prediction !== sample.prediction) {
    throw new Error(`JS prediction mismatch on sample ${sample.index}`);
  }
  const sum = result.probabilities.reduce((a, b) => a + b, 0);
  if (Math.abs(sum - 1) > 1e-5) {
    throw new Error(`Softmax sum ${sum}`);
  }
}

const blank = new Uint8ClampedArray(64 * 64 * 4);
for (let i = 3; i < blank.length; i += 4) blank[i] = 255;
const gray = rgbaToGray(blank, 64, 64);
const empty = preprocessGray(gray, 64, 64, 'standard');
if (empty.ok) {
  throw new Error('Empty canvas should not produce a prediction input');
}

console.log(JSON.stringify({ samples: samples.length, maxLogitDelta: maxDelta, emptyRejected: true }));
if (maxDelta > 1e-4) {
  throw new Error(`JS/PyTorch logit delta ${maxDelta} exceeds tolerance`);
}
