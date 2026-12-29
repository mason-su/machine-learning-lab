"""Intermediate activations, neuron indexing and weighted-input identities."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_activations import intermediates  # noqa: E402
from scripts.mlp import WEB_MODEL_DIR, load_baseline_model  # noqa: E402

TOL = 1e-4


class ActivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = load_baseline_model()
        cls.samples = json.loads((ROOT / 'results' / 'consistency_samples.json').read_text(encoding='utf-8'))
        cls.packed = np.fromfile(WEB_MODEL_DIR / 'baseline_mlp.weights.bin', dtype='<f4')
        cls.w1 = cls.packed[: 1024 * 784].reshape(1024, 784)
        cls.b1 = cls.packed[1024 * 784: 1024 * 784 + 1024]

    def test_hidden_shapes_and_relu(self):
        sample = self.samples[0]
        vector = torch.tensor(sample['input'], dtype=torch.float32)[None, :]
        with torch.no_grad():
            acts = intermediates(self.model, vector)
            logits = self.model(vector)[0].numpy()
        self.assertEqual(acts['hidden1_pre'].shape, (1024,))
        self.assertEqual(acts['hidden2_post'].shape, (1024,))
        np.testing.assert_allclose(acts['hidden1_post'], np.maximum(acts['hidden1_pre'], 0), atol=0)
        np.testing.assert_allclose(acts['logits'], logits, atol=TOL)
        self.assertEqual(int(acts['logits'].argmax()), sample['prediction'])

    def test_neuron_weight_index(self):
        state = self.model.state_dict()
        np.testing.assert_allclose(self.w1[17], state['0.weight'][17].numpy(), atol=0)
        self.assertAlmostEqual(float(self.b1[17]), float(state['0.bias'][17]), places=6)

    def test_weighted_input_identity(self):
        sample = self.samples[1]
        x = np.asarray(sample['input'], dtype=np.float32)
        neuron = 17
        weighted = x * self.w1[neuron]
        z = float(weighted.sum() + self.b1[neuron])
        vector = torch.tensor(x, dtype=torch.float32)[None, :]
        with torch.no_grad():
            acts = intermediates(self.model, vector)
        self.assertAlmostEqual(z, float(acts['hidden1_pre'][neuron]), places=4)
        self.assertAlmostEqual(max(0.0, z), float(acts['hidden1_post'][neuron]), places=4)


if __name__ == '__main__':
    unittest.main()
