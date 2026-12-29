"""Raw MNIST evaluation and a canvas-preprocessing sanity check on MNIST digits."""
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

from preprocessing import preprocess_rgba  # noqa: E402
from scripts.mlp import evaluate, load_baseline_model, load_held_out_test  # noqa: E402


def mnist_to_canvas(image_28: np.ndarray, canvas=560, scale=12, origin=(80, 70)) -> np.ndarray:
    rgba = np.zeros((canvas, canvas, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    pixels = np.clip(image_28.reshape(28, 28) * 255.0, 0, 255).astype(np.uint8)
    oy, ox = origin
    for y in range(28):
        for x in range(28):
            value = int(pixels[y, x])
            if value == 0:
                continue
            rgba[oy + y * scale:oy + (y + 1) * scale, ox + x * scale:ox + (x + 1) * scale, :3] = value
    return rgba


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = load_baseline_model()
        cls.xtest, cls.ytest = load_held_out_test('cpu')

    def test_raw_mnist_held_out_accuracy_recorded(self):
        metrics = evaluate(self.model, self.xtest, self.ytest)
        self.assertEqual(metrics['n'], 10000)
        self.assertGreater(metrics['accuracy'], 0.97)
        report_path = ROOT / 'results' / 'export_report.json'
        if report_path.exists():
            recorded = json.loads(report_path.read_text(encoding='utf-8'))['held_out_test']['accuracy']
            self.assertAlmostEqual(metrics['accuracy'], recorded, places=6)

    def test_canvas_pipeline_on_mnist_digits(self):
        # One frozen pass over a small deterministic subset; not used to retune anything.
        indices = list(range(0, 40))
        correct = 0
        with torch.no_grad():
            for idx in indices:
                canvas = mnist_to_canvas(self.xtest[idx].numpy())
                processed = preprocess_rgba(canvas, mode='standard')
                logits = self.model(torch.from_numpy(processed['input'])[None, :])
                pred = int(logits.argmax())
                correct += int(pred == int(self.ytest[idx]))
        self.assertGreaterEqual(correct, 30)


if __name__ == '__main__':
    unittest.main()
