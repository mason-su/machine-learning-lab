"""Export the baseline MLP to ONNX and a browser weight buffer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mlp import (  # noqa: E402
    BASELINE_CONFIG,
    DEMO_CHECKPOINT,
    WEB_MODEL_DIR,
    count_parameters,
    evaluate,
    flatten_parameters,
    load_baseline_model,
    load_held_out_test,
    load_study_split,
)
from scripts.mlp import DEMO_CHECKPOINT, ORIGINAL_CHECKPOINT  # noqa: E402
from scripts.train_baseline import _copy_original  # noqa: E402


def export_onnx(model: torch.nn.Module, path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, 784, dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=['input'],
        output_names=['logits'],
        opset_version=17,
        dynamo=False,
        dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
    )


def main() -> None:
    if not DEMO_CHECKPOINT.exists():
        if not ORIGINAL_CHECKPOINT.exists():
            raise FileNotFoundError('Baseline checkpoint missing; run scripts/train_baseline.py first')
        _copy_original()
    model, payload = load_baseline_model(DEMO_CHECKPOINT)
    model.eval()
    WEB_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    onnx_path = WEB_MODEL_DIR / 'baseline_mlp.onnx'
    weights_path = WEB_MODEL_DIR / 'baseline_mlp.weights.bin'
    export_onnx(model, onnx_path)
    packed = flatten_parameters(model)
    packed.tofile(weights_path)

    device = torch.device('cpu')
    _, _, xva, yva = load_study_split(device)
    val = evaluate(model, xva, yva)
    xtest, ytest = load_held_out_test(device)
    test = evaluate(model, xtest, ytest)

    # Deterministic samples for numerical consistency tests.
    sample_idx = [0, 1, 2, 7, 11, 42, 100, 123]
    samples = []
    with torch.no_grad():
        for idx in sample_idx:
            vector = xtest[idx:idx + 1]
            logits = model(vector)[0]
            probs = torch.softmax(logits, dim=0)
            samples.append({
                'index': idx,
                'label': int(ytest[idx]),
                'input': vector[0].cpu().numpy().astype(np.float32).tolist(),
                'logits': logits.cpu().numpy().astype(np.float32).tolist(),
                'softmax': probs.cpu().numpy().astype(np.float32).tolist(),
                'prediction': int(logits.argmax()),
            })

    config = {
        'id': 'baseline_mlp',
        'name': 'Baseline MLP — Original MNIST Training',
        'engine': 'javascript-mlp',
        'onnx': 'models/baseline_mlp.onnx',
        'weights': 'models/baseline_mlp.weights.bin',
        'architecture': [784, 1024, 1024, 10],
        'layers': [
            {'type': 'linear', 'in': 784, 'out': 1024},
            {'type': 'relu'},
            {'type': 'linear', 'in': 1024, 'out': 1024},
            {'type': 'relu'},
            {'type': 'linear', 'in': 1024, 'out': 10},
        ],
        'parameter_count': count_parameters(model),
        'activation': 'ReLU',
        'initialization': 'He',
        'optimizer': 'SGD',
        'momentum': 0,
        'learning_rate': 0.2,
        'learning_rate_schedule': 'constant',
        'batch_size': 16,
        'dropout': False,
        'weight_decay': 0,
        'loss': 'cross-entropy',
        'epochs': 20,
        'seed': 1234,
        'input_normalization': 'pixel / 255.0',
        'input_shape': [1, 784],
        'data_augmentation': 'Disabled',
        'checkpoint': {
            'source': 'original Core sweep best_models/core.pt',
            'id': payload.get('id', BASELINE_CONFIG['id']),
            'best_epoch': payload.get('best_epoch'),
            'best_val_acc_recorded': payload.get('best_val_acc'),
            'weights': 'best validation checkpoint, not a newly tuned model',
        },
        'metrics': {
            'validation_accuracy': val['accuracy'],
            'validation_loss': val['loss'],
            'validation_n': val['n'],
            'historical_grid_search_final_val_accuracy': 0.9858,
            'held_out_test_accuracy': test['accuracy'],
            'held_out_test_n': test['n'],
            'held_out_test_note': (
                'Independent MNIST test evaluation after the demo model was frozen. '
                'This is not handwritten-user accuracy and was not used for model selection.'
            ),
        },
        'selection': {
            'criterion': 'highest final validation accuracy in the 7,644-run study',
            'study_id': BASELINE_CONFIG['id'],
        },
    }
    (WEB_MODEL_DIR / 'model_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    results_dir = ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    (results_dir / 'export_report.json').write_text(json.dumps({
        'onnx_bytes': onnx_path.stat().st_size,
        'weights_bytes': weights_path.stat().st_size,
        'validation': val,
        'held_out_test': test,
        'checkpoint_id': payload.get('id'),
        'best_epoch': payload.get('best_epoch'),
    }, indent=2), encoding='utf-8')
    (results_dir / 'consistency_samples.json').write_text(json.dumps(samples), encoding='utf-8')
    print(f'Wrote {onnx_path} ({onnx_path.stat().st_size} bytes)')
    print(f'Wrote {weights_path} ({weights_path.stat().st_size} bytes)')
    print(f"Validation accuracy: {val['accuracy']:.4%} on {val['n']} images")
    print(f"Held-out test accuracy: {test['accuracy']:.4%} on {test['n']} images")


if __name__ == '__main__':
    main()
