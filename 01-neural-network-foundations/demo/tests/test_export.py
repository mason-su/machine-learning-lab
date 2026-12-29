"""ONNX export and packed-weight consistency tests."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mlp import WEB_MODEL_DIR, load_baseline_model  # noqa: E402
from scripts.verify_export import TOL, js_forward, softmax  # noqa: E402


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = load_baseline_model()
        cls.onnx_path = WEB_MODEL_DIR / 'baseline_mlp.onnx'
        cls.weights_path = WEB_MODEL_DIR / 'baseline_mlp.weights.bin'
        cls.samples = json.loads((ROOT / 'results' / 'consistency_samples.json').read_text(encoding='utf-8'))

    def test_exported_files_exist(self):
        self.assertTrue(self.onnx_path.exists())
        self.assertTrue(self.weights_path.exists())
        self.assertGreater(self.onnx_path.stat().st_size, 1000)
        self.assertEqual(self.weights_path.stat().st_size, 1_863_690 * 4)

    def test_onnx_session_and_pytorch_agree(self):
        session = ort.InferenceSession(str(self.onnx_path), providers=['CPUExecutionProvider'])
        name = session.get_inputs()[0].name
        weights = np.fromfile(self.weights_path, dtype='<f4')
        with torch.no_grad():
            for sample in self.samples:
                vector = np.asarray(sample['input'], dtype=np.float32)
                torch_logits = self.model(torch.from_numpy(vector)[None, :]).numpy()[0]
                onnx_logits = session.run(None, {name: vector[None, :]})[0][0]
                js_logits = js_forward(weights, vector)
                self.assertEqual(tuple(onnx_logits.shape), (10,))
                np.testing.assert_allclose(torch_logits, onnx_logits, atol=TOL, rtol=TOL)
                np.testing.assert_allclose(torch_logits, js_logits, atol=TOL, rtol=TOL)
                self.assertEqual(int(torch_logits.argmax()), int(onnx_logits.argmax()))
                probs = softmax(torch_logits)
                self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
                self.assertTrue(np.isfinite(torch_logits).all())


if __name__ == '__main__':
    unittest.main()
