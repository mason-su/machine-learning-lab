"""Dump intermediate activations for browser/PyTorch consistency tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mlp import WEB_MODEL_DIR, load_baseline_model  # noqa: E402


def intermediates(model: torch.nn.Module, vector: torch.Tensor) -> dict:
    hidden1_pre = model[0](vector)
    hidden1_post = model[1](hidden1_pre)
    hidden2_pre = model[2](hidden1_post)
    hidden2_post = model[3](hidden2_pre)
    logits = model[4](hidden2_post)
    probs = torch.softmax(logits, dim=1)
    return {
        'hidden1_pre': hidden1_pre[0].detach().cpu().numpy().astype(np.float32),
        'hidden1_post': hidden1_post[0].detach().cpu().numpy().astype(np.float32),
        'hidden2_pre': hidden2_pre[0].detach().cpu().numpy().astype(np.float32),
        'hidden2_post': hidden2_post[0].detach().cpu().numpy().astype(np.float32),
        'logits': logits[0].detach().cpu().numpy().astype(np.float32),
        'softmax': probs[0].detach().cpu().numpy().astype(np.float32),
    }


def main() -> None:
    model, _ = load_baseline_model()
    samples = json.loads((ROOT / 'results' / 'consistency_samples.json').read_text(encoding='utf-8'))
    packed = np.fromfile(WEB_MODEL_DIR / 'baseline_mlp.weights.bin', dtype='<f4')
    dumped = []
    with torch.no_grad():
        for sample in samples:
            vector = torch.tensor(sample['input'], dtype=torch.float32)[None, :]
            acts = intermediates(model, vector)
            dumped.append({
                'index': sample['index'],
                'prediction': int(acts['logits'].argmax()),
                'hidden1_pre': acts['hidden1_pre'].tolist(),
                'hidden1_post': acts['hidden1_post'].tolist(),
                'hidden2_pre': acts['hidden2_pre'].tolist(),
                'hidden2_post': acts['hidden2_post'].tolist(),
                'logits': acts['logits'].tolist(),
                'softmax': acts['softmax'].tolist(),
            })
    # Neuron 0 of hidden layer 1: first 784 weights, then later tests can recompute z.
    w1 = packed[: 1024 * 784].reshape(1024, 784)
    b1 = packed[1024 * 784: 1024 * 784 + 1024]
    (ROOT / 'results' / 'activation_samples.json').write_text(json.dumps({
        'samples': dumped,
        'hidden1_neuron0_bias': float(b1[0]),
        'hidden1_neuron0_weight0': float(w1[0, 0]),
        'hidden1_neuron17_weight3': float(w1[17, 3]),
    }), encoding='utf-8')
    print(f'Wrote {len(dumped)} activation samples')


if __name__ == '__main__':
    main()
