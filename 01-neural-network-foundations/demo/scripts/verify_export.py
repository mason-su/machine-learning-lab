"""Compare PyTorch, ONNX Runtime and the packed browser weights."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mlp import WEB_MODEL_DIR, load_baseline_model  # noqa: E402

TOL = 1e-4


def js_forward(weights: np.ndarray, vector: np.ndarray) -> np.ndarray:
    offset = 0

    def take(n: int) -> np.ndarray:
        nonlocal offset
        out = weights[offset:offset + n]
        offset += n
        return out

    def linear(x, inn, out):
        w = take(out * inn).reshape(out, inn)
        b = take(out)
        return w @ x + b

    hidden1 = np.maximum(linear(vector, 784, 1024), 0.0)
    hidden2 = np.maximum(linear(hidden1, 1024, 1024), 0.0)
    return linear(hidden2, 1024, 10)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def main() -> None:
    model, _ = load_baseline_model()
    samples = json.loads((ROOT / 'results' / 'consistency_samples.json').read_text(encoding='utf-8'))
    weights = np.fromfile(WEB_MODEL_DIR / 'baseline_mlp.weights.bin', dtype='<f4')
    session = ort.InferenceSession(str(WEB_MODEL_DIR / 'baseline_mlp.onnx'), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    max_onnx = 0.0
    max_js = 0.0
    rows = []
    with torch.no_grad():
        for sample in samples:
            vector = np.asarray(sample['input'], dtype=np.float32)
            torch_logits = model(torch.from_numpy(vector)[None, :]).numpy()[0]
            onnx_logits = session.run(None, {input_name: vector[None, :]})[0][0]
            js_logits = js_forward(weights, vector)
            onnx_delta = float(np.max(np.abs(torch_logits - onnx_logits)))
            js_delta = float(np.max(np.abs(torch_logits - js_logits)))
            max_onnx = max(max_onnx, onnx_delta)
            max_js = max(max_js, js_delta)
            torch_prob = softmax(torch_logits)
            row = {
                'index': sample['index'],
                'label': sample['label'],
                'pytorch_pred': int(torch_logits.argmax()),
                'onnx_pred': int(onnx_logits.argmax()),
                'js_pred': int(js_logits.argmax()),
                'onnx_max_abs_logit_delta': onnx_delta,
                'js_max_abs_logit_delta': js_delta,
                'softmax_sum': float(torch_prob.sum()),
                'finite': bool(np.isfinite(torch_logits).all()),
            }
            rows.append(row)
            if row['pytorch_pred'] != row['onnx_pred'] or row['pytorch_pred'] != row['js_pred']:
                raise SystemExit(f'Prediction mismatch: {row}')

    report = {
        'samples': len(rows),
        'max_onnx_logit_delta': max_onnx,
        'max_js_logit_delta': max_js,
        'tolerance': TOL,
        'input_shape': [1, 784],
        'output_shape': [1, 10],
        'rows': rows,
    }
    (ROOT / 'results' / 'verify_export.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in report if k != 'rows'}, indent=2))
    if max_onnx > TOL or max_js > TOL:
        raise SystemExit('Numerical consistency check failed')
    print('PyTorch, ONNX Runtime and packed browser weights agree within tolerance.')


if __name__ == '__main__':
    main()
