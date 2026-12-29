"""Model loading, shape and numerical sanity tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mlp import (  # noqa: E402
    BASELINE_CONFIG,
    count_parameters,
    load_baseline_model,
    load_study_split,
)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.payload = load_baseline_model()

    def test_parameter_count(self):
        self.assertEqual(count_parameters(self.model), BASELINE_CONFIG['parameter_count'])

    def test_architecture_shapes(self):
        state = self.model.state_dict()
        self.assertEqual(tuple(state['0.weight'].shape), (1024, 784))
        self.assertEqual(tuple(state['2.weight'].shape), (1024, 1024))
        self.assertEqual(tuple(state['4.weight'].shape), (10, 1024))

    def test_forward_shapes_and_softmax(self):
        x = torch.rand(3, 784)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
        self.assertEqual(tuple(logits.shape), (3, 10))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-6))

    def test_deterministic_repeat(self):
        x = torch.linspace(0, 1, 784).repeat(1, 1)
        with torch.no_grad():
            a = self.model(x)
            b = self.model(x)
        self.assertTrue(torch.equal(a, b))

    def test_validation_accuracy_matches_checkpoint(self):
        _, _, xva, yva = load_study_split('cpu')
        correct = 0
        with torch.no_grad():
            for start in range(0, len(xva), 1024):
                pred = self.model(xva[start:start + 1024]).argmax(1)
                correct += int((pred == yva[start:start + 1024]).sum())
        acc = correct / len(xva)
        self.assertAlmostEqual(acc, 0.9858, places=4)
        recorded = self.payload.get('best_val_acc')
        if recorded is not None:
            self.assertAlmostEqual(float(recorded), 0.9858, places=4)

    def test_checkpoint_config_if_present(self):
        cfg = self.payload.get('config')
        if not cfg:
            self.skipTest('checkpoint has no config block')
        self.assertEqual(int(cfg['depth']), 2)
        self.assertEqual(int(cfg['width']), 1024)
        self.assertEqual(int(cfg['batch_size']), 16)
        self.assertAlmostEqual(float(cfg['learning_rate']), 0.2)


if __name__ == '__main__':
    unittest.main()
