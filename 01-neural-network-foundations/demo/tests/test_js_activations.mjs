import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { BrowserMLP } from '../web/js/inference.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const samples = JSON.parse(readFileSync(join(root, 'results', 'consistency_samples.json'), 'utf8'));
const reference = JSON.parse(readFileSync(join(root, 'results', 'activation_samples.json'), 'utf8'));
const weights = readFileSync(join(root, 'web', 'models', 'baseline_mlp.weights.bin'));

const model = new BrowserMLP();
const packed = new Float32Array(weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));
const architecture = [
  { id: 'hidden1', name: 'Hidden Layer 1', in: 784, out: 1024, relu: true },
  { id: 'hidden2', name: 'Hidden Layer 2', in: 1024, out: 1024, relu: true },
  { id: 'output', name: 'Output Layer', in: 1024, out: 10, relu: false },
];
let offset = 0;
model.layers = architecture.map((layer) => {
  const weightCount = layer.in * layer.out;
  const weight = packed.subarray(offset, offset + weightCount);
  offset += weightCount;
  const bias = packed.subarray(offset, offset + layer.out);
  offset += layer.out;
  return { ...layer, weight, bias };
});
model.loaded = true;

function maxDelta(a, b) {
  let max = 0;
  for (let i = 0; i < a.length; i += 1) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}

let maxAct = 0;
for (let s = 0; s < samples.length; s += 1) {
  const input = Float32Array.from(samples[s].input);
  const result = model.predict(input);
  const ref = reference.samples[s];
  if (result.prediction !== samples[s].prediction) {
    throw new Error(`Prediction changed on sample ${samples[s].index}`);
  }
  maxAct = Math.max(
    maxAct,
    maxDelta(result.hidden1Pre, ref.hidden1_pre),
    maxDelta(result.hidden1Post, ref.hidden1_post),
    maxDelta(result.hidden2Pre, ref.hidden2_pre),
    maxDelta(result.hidden2Post, ref.hidden2_post),
    maxDelta(result.logits, ref.logits),
    maxDelta(result.probabilities, ref.softmax),
  );
  const inspected = model.inspectNeuron('hidden1', 17, input);
  if (Math.abs(inspected.pre - result.hidden1Pre[17]) > 1e-4) {
    throw new Error('Weighted-input reconstruction does not match hidden1 pre-activation');
  }
  if (Math.abs(inspected.post - result.hidden1Post[17]) > 1e-4) {
    throw new Error('ReLU reconstruction does not match hidden1 post-activation');
  }
}

const neuronWeights = model.neuronWeights('hidden1', 17);
if (Math.abs(neuronWeights[3] - reference.hidden1_neuron17_weight3) > 0) {
  throw new Error('Neuron 17 weight index mismatch');
}

console.log(JSON.stringify({ samples: samples.length, maxActivationDelta: maxAct }));
if (maxAct > 1e-4) {
  throw new Error(`Activation delta ${maxAct} exceeds tolerance`);
}
