"""Baseline MLP used by the interactive demo.

The architecture matches the winning Core configuration from the 7,644-run
MNIST MLP study: 784-1024-1024-10, ReLU, He initialization. This module is
self-contained so the published demo does not depend on unpublished local
sweep runners.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

DEMO_ROOT = Path(__file__).resolve().parents[1]
FOUNDATIONS_ROOT = DEMO_ROOT.parent
REPO_ROOT = FOUNDATIONS_ROOT.parent

BASELINE_CONFIG = {
    'id': 'core_e8262e4c52951c',
    'suite': 'core',
    'depth': 2,
    'width': 1024,
    'batch_size': 16,
    'learning_rate': 0.2,
    'pattern': 'constant',
    'optimizer': 'sgd',
    'activation': 'relu',
    'initialization': 'he',
    'dropout': 0.0,
    'weight_decay': 0.0,
    'scheduler': 'constant',
    'momentum': 0.0,
    'epochs': 20,
    'seed': 1234,
    'split_seed': 2026,
    'val_size': 5000,
    'input_size': 784,
    'output_size': 10,
    'parameter_count': 1_863_690,
}

ORIGINAL_CHECKPOINT = (
    FOUNDATIONS_ROOT
    / 'outputs'
    / 'hyperparameters'
    / 'comprehensive'
    / 'full_2026'
    / 'best_models'
    / 'core.pt'
)
DEMO_CHECKPOINT = DEMO_ROOT / 'checkpoints' / 'baseline_mlp.pt'
WEB_MODEL_DIR = DEMO_ROOT / 'web' / 'models'


def build_baseline_mlp() -> nn.Sequential:
    """Return the untrained baseline Sequential MLP."""
    dims = [784, 1024, 1024, 10]
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        linear = nn.Linear(dims[i], dims[i + 1])
        nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(payload, dict) and 'state' in payload:
        return payload
    if isinstance(payload, dict) and 'state_dict' in payload:
        return {'state': payload['state_dict'], **payload}
    if isinstance(payload, dict) and all(hasattr(v, 'shape') for v in payload.values()):
        return {'state': payload}
    raise ValueError(f'Unrecognized checkpoint format: {path}')


def load_baseline_model(path: Path | None = None) -> tuple[nn.Sequential, dict]:
    checkpoint_path = Path(path) if path else resolve_checkpoint()
    payload = load_checkpoint(checkpoint_path)
    model = build_baseline_mlp()
    model.load_state_dict(payload['state'])
    model.eval()
    if count_parameters(model) != BASELINE_CONFIG['parameter_count']:
        raise RuntimeError('Loaded model parameter count does not match the baseline configuration')
    return model, payload


def resolve_checkpoint() -> Path:
    if DEMO_CHECKPOINT.exists():
        return DEMO_CHECKPOINT
    if ORIGINAL_CHECKPOINT.exists():
        return ORIGINAL_CHECKPOINT
    raise FileNotFoundError(
        'Baseline checkpoint not found. Expected '
        f'{DEMO_CHECKPOINT} or {ORIGINAL_CHECKPOINT}'
    )


def load_study_split(device: torch.device | str = 'cpu'):
    """Reproduce the study train/validation split: 55,000 / 5,000, seed 2026."""
    import sys

    if str(FOUNDATIONS_ROOT) not in sys.path:
        sys.path.insert(0, str(FOUNDATIONS_ROOT))
    from dataset.mnist import load_mnist

    (images, labels), _ = load_mnist(normalize=True, one_hot_label=False)
    if len(images) != 60000:
        raise ValueError('Expected 60,000 MNIST training examples')
    perm = np.random.default_rng(BASELINE_CONFIG['split_seed']).permutation(len(images))
    val_size = BASELINE_CONFIG['val_size']
    train_idx, val_idx = perm[:-val_size], perm[-val_size:]
    tensors = (
        images[train_idx],
        labels[train_idx].astype('int64'),
        images[val_idx],
        labels[val_idx].astype('int64'),
    )
    return tuple(torch.as_tensor(z, device=device) for z in tensors)


def load_held_out_test(device: torch.device | str = 'cpu'):
    import sys

    if str(FOUNDATIONS_ROOT) not in sys.path:
        sys.path.insert(0, str(FOUNDATIONS_ROOT))
    from dataset.mnist import load_mnist

    _, (images, labels) = load_mnist(normalize=True, one_hot_label=False)
    return (
        torch.as_tensor(images, device=device),
        torch.as_tensor(labels.astype('int64'), device=device),
    )


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, chunk: int = 4096) -> dict:
    model.eval()
    n = len(x)
    loss_sum = 0.0
    correct = 0
    for start in range(0, n, chunk):
        logits = model(x[start:start + chunk])
        target = y[start:start + chunk]
        loss_sum += float(nn.functional.cross_entropy(logits, target, reduction='sum'))
        correct += int((logits.argmax(dim=1) == target).sum())
    return {'loss': loss_sum / n, 'accuracy': correct / n, 'n': n, 'correct': correct}


def flatten_parameters(model: nn.Module) -> np.ndarray:
    """Return float32 parameters in Sequential Linear order, PyTorch row-major."""
    chunks = []
    for module in model:
        if isinstance(module, nn.Linear):
            chunks.append(module.weight.detach().cpu().numpy().astype('<f4').ravel())
            chunks.append(module.bias.detach().cpu().numpy().astype('<f4').ravel())
    packed = np.concatenate(chunks)
    if packed.size != BASELINE_CONFIG['parameter_count']:
        raise RuntimeError(f'Packed {packed.size} values, expected {BASELINE_CONFIG["parameter_count"]}')
    return packed
