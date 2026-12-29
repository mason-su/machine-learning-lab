"""Canvas preprocessing tests for empty, tiny, large and off-centre inputs."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing import (  # noqa: E402
    bilinear_resize,
    preprocess_rgba,
    rgba_to_gray,
    to_model_input,
)


def blank(size=560):
    image = np.zeros((size, size, 4), dtype=np.uint8)
    image[..., 3] = 255
    return image


def draw_rect(image, x0, y0, x1, y1, value=255):
    image[y0:y1, x0:x1, :3] = value
    return image


def draw_stroke(image, points, radius):
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    for x, y in points:
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        image[mask, :3] = 255
    return image


class PreprocessingTests(unittest.TestCase):
    def test_empty_canvas_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_rgba(blank())

    def test_single_pixel_rejected(self):
        image = blank()
        image[100, 100, :3] = 255
        with self.assertRaises(ValueError):
            preprocess_rgba(image)

    def test_short_stroke_and_small_digit(self):
        image = blank()
        draw_stroke(image, [(80, 80), (84, 90), (88, 100)], radius=3)
        result = preprocess_rgba(image)
        self.assertEqual(result['preview'].shape, (28, 28))
        self.assertEqual(result['input'].shape, (784,))
        self.assertTrue(np.isfinite(result['input']).all())
        self.assertGreaterEqual(result['input'].min(), 0.0)
        self.assertLessEqual(result['input'].max(), 1.0)

    def test_large_offcentre_thick_stroke(self):
        image = blank(720)
        draw_stroke(image, [(40 + i, 50 + 2 * i) for i in range(180)], radius=18)
        result = preprocess_rgba(image, mode='standard')
        preview = result['preview']
        self.assertEqual(preview.shape, (28, 28))
        self.assertGreater(preview.max(), 0)
        # Content should occupy the interior rather than only a corner.
        self.assertGreater(preview[8:20, 8:20].sum(), preview[:4, :].sum())

    def test_aspect_ratio_preserved_for_tall_digit(self):
        image = blank()
        draw_rect(image, 260, 80, 290, 420)
        result = preprocess_rgba(image)
        preview = result['preview']
        ink = preview > 12
        rows = np.where(ink.any(1))[0]
        cols = np.where(ink.any(0))[0]
        height = rows[-1] - rows[0] + 1
        width = cols[-1] - cols[0] + 1
        self.assertGreater(height, width)
        self.assertLessEqual(max(height, width), 22)

    def test_basic_resize_differs_from_standard_on_offcentre_input(self):
        image = blank()
        draw_rect(image, 20, 20, 80, 160)
        standard = preprocess_rgba(image, mode='standard')['preview']
        basic = preprocess_rgba(image, mode='basic')['preview']
        self.assertFalse(np.allclose(standard, basic))
        self.assertEqual(basic.shape, (28, 28))

    def test_normalization_matches_training(self):
        image = blank()
        draw_rect(image, 200, 180, 280, 360)
        result = preprocess_rgba(image)
        expected = to_model_input(result['preview'])
        np.testing.assert_allclose(result['input'], expected)
        np.testing.assert_allclose(result['input'], result['preview'].reshape(784) / 255.0)

    def test_transparent_background_composited_on_black(self):
        image = np.zeros((64, 64, 4), dtype=np.uint8)
        image[20:40, 20:40] = (255, 255, 255, 255)
        gray = rgba_to_gray(image)
        self.assertEqual(float(gray[0, 0]), 0.0)
        self.assertGreater(float(gray[30, 30]), 250)

    def test_high_dpi_canvas_size(self):
        image = blank(1120)
        draw_stroke(image, [(300, 200 + i) for i in range(400)], radius=16)
        result = preprocess_rgba(image)
        self.assertEqual(result['input'].shape, (784,))
        self.assertTrue(np.isfinite(result['preview']).all())

    def test_bilinear_identity(self):
        src = np.arange(16, dtype=np.float32).reshape(4, 4)
        out = bilinear_resize(src, 4, 4)
        np.testing.assert_allclose(out, src)


if __name__ == '__main__':
    unittest.main()
