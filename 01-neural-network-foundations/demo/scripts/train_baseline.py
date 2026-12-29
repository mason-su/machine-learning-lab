"""Prepare the baseline MLP checkpoint used by the interactive demo.

The original sweep already saved the winning Core checkpoint. This script
reuses that file when it is present. It retrains only this one configuration
if the checkpoint is missing, using the same split, seed and hyperparameters.
It never reruns the 7,644-configuration grid.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mlp import (  # noqa: E402
    BASELINE_CONFIG,
    DEMO_CHECKPOINT,
    FOUNDATIONS_ROOT,
    ORIGINAL_CHECKPOINT,
    build_baseline_mlp,
    count_parameters,
    evaluate,
    load_baseline_model,
    load_study_split,
)


def _set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _copy_original() -> Path:
    DEMO_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ORIGINAL_CHECKPOINT, DEMO_CHECKPOINT)
    return DEMO_CHECKPOINT


def retrain(device: torch.device) -> dict:
    """Train only the winning configuration. Used when no checkpoint exists."""
    _set_seed(BASELINE_CONFIG['seed'])
    model = build_baseline_mlp().to(device)
    xtr, ytr, xva, yva = load_study_split(device)
    loader = DataLoader(
        TensorDataset(xtr, ytr),
        batch_size=BASELINE_CONFIG['batch_size'],
        shuffle=True,
        generator=torch.Generator().manual_seed(BASELINE_CONFIG['seed']),
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=BASELINE_CONFIG['learning_rate'],
        momentum=BASELINE_CONFIG['momentum'],
        weight_decay=BASELINE_CONFIG['weight_decay'],
    )
    history = []
    best = {'accuracy': -1.0, 'epoch': 0, 'state': None, 'loss': None}
    started = time.time()
    for epoch in range(1, BASELINE_CONFIG['epochs'] + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        train_metrics = evaluate(model, xtr, ytr)
        val_metrics = evaluate(model, xva, yva)
        history.append({
            'epoch': epoch,
            'train_acc': train_metrics['accuracy'],
            'val_acc': val_metrics['accuracy'],
            'val_loss': val_metrics['loss'],
        })
        print(
            f"epoch {epoch:02d}  train {train_metrics['accuracy']:.4f}  "
            f"val {val_metrics['accuracy']:.4f}"
        )
        if val_metrics['accuracy'] > best['accuracy']:
            best = {
                'accuracy': val_metrics['accuracy'],
                'epoch': epoch,
                'loss': val_metrics['loss'],
                'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
    DEMO_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'id': BASELINE_CONFIG['id'],
        'config': BASELINE_CONFIG,
        'state': best['state'],
        'best_val_acc': best['accuracy'],
        'best_val_loss': best['loss'],
        'best_epoch': best['epoch'],
        'retrained': True,
        'history': history,
        'train_seconds': time.time() - started,
        'note': (
            'Retrained because the original sweep checkpoint was missing. '
            'Differences from the original runner may exist in DataLoader shuffling.'
        ),
    }
    torch.save(payload, DEMO_CHECKPOINT)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force-retrain', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    source = 'demo-copy'
    if args.force_retrain or (not DEMO_CHECKPOINT.exists() and not ORIGINAL_CHECKPOINT.exists()):
        print('No reusable checkpoint found; retraining the single baseline configuration.')
        payload = retrain(torch.device(args.device))
        source = 'retrained'
    elif ORIGINAL_CHECKPOINT.exists() and not DEMO_CHECKPOINT.exists():
        print(f'Reusing original checkpoint: {ORIGINAL_CHECKPOINT}')
        _copy_original()
        payload = None
        source = 'original-sweep'
    elif ORIGINAL_CHECKPOINT.exists() and DEMO_CHECKPOINT.exists():
        print(f'Demo checkpoint already present: {DEMO_CHECKPOINT}')
        payload = None
        source = 'demo-copy'
    else:
        print(f'Using existing demo checkpoint: {DEMO_CHECKPOINT}')
        payload = None

    model, loaded = load_baseline_model(DEMO_CHECKPOINT)
    device = torch.device('cpu')
    xtr, ytr, xva, yva = load_study_split(device)
    val = evaluate(model, xva, yva)
    train = evaluate(model, xtr, ytr)
    report = {
        'source': source,
        'checkpoint': str(DEMO_CHECKPOINT),
        'original_checkpoint_preserved': ORIGINAL_CHECKPOINT.exists(),
        'parameter_count': count_parameters(model),
        'checkpoint_id': loaded.get('id'),
        'best_epoch': loaded.get('best_epoch'),
        'best_val_acc_recorded': loaded.get('best_val_acc'),
        'recomputed_train_accuracy': train['accuracy'],
        'recomputed_val_accuracy': val['accuracy'],
        'recomputed_val_loss': val['loss'],
        'retrained': bool(loaded.get('retrained')),
    }
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'checkpoint_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if payload is not None:
        print('Retrain complete. Historical 98.58% remains a separate grid-search result.')


if __name__ == '__main__':
    main()
