"""Reference MNIST-style canvas preprocessing used by demo tests.

The browser implementation in web/js/preprocessing.js follows the same steps.
Training inputs are float32 pixels divided by 255, flattened row-major to 784.
"""
from __future__ import annotations

import math

import numpy as np

FOREGROUND_THRESHOLD = 12
TARGET_CONTENT = 20
MIN_INK_PIXELS = 4
MIN_INK_MASS = 40.0


def rgba_to_gray(rgba: np.ndarray) -> np.ndarray:
    """Convert HxWx4 uint8 RGBA, composited on black, to float32 grayscale 0-255."""
    if rgba.ndim != 3 or rgba.shape[2] not in (3, 4):
        raise ValueError('Expected HxWx3 or HxWx4 image')
    rgb = rgba[..., :3].astype(np.float32)
    if rgba.shape[2] == 4:
        alpha = rgba[..., 3].astype(np.float32) / 255.0
        rgb = rgb * alpha[..., None]
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _bbox(gray: np.ndarray, threshold: float = FOREGROUND_THRESHOLD):
    mask = gray > threshold
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def bilinear_resize(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    src_h, src_w = image.shape
    if out_h <= 0 or out_w <= 0:
        raise ValueError('Output size must be positive')
    if src_h == out_h and src_w == out_w:
        return image.astype(np.float32, copy=True)
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * src_h / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * src_w / out_w - 0.5
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    wy = ys - y0
    wx = xs - x0
    y0 = np.clip(y0, 0, src_h - 1)
    y1 = np.clip(y1, 0, src_h - 1)
    x0 = np.clip(x0, 0, src_w - 1)
    x1 = np.clip(x1, 0, src_w - 1)
    Ia = image[y0][:, x0]
    Ib = image[y0][:, x1]
    Ic = image[y1][:, x0]
    Id = image[y1][:, x1]
    wa = (1.0 - wy)[:, None] * (1.0 - wx)[None, :]
    wb = (1.0 - wy)[:, None] * wx[None, :]
    wc = wy[:, None] * (1.0 - wx)[None, :]
    wd = wy[:, None] * wx[None, :]
    return (Ia * wa + Ib * wb + Ic * wc + Id * wd).astype(np.float32)


def _center_of_mass(image: np.ndarray) -> tuple[float, float]:
    mass = float(image.sum())
    if mass <= 0:
        return (image.shape[1] - 1) / 2.0, (image.shape[0] - 1) / 2.0
    ys, xs = np.indices(image.shape)
    cx = float((xs * image).sum() / mass)
    cy = float((ys * image).sum() / mass)
    return cx, cy


def _shift(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(image)
    h, w = image.shape
    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    width = w - abs(dx)
    height = h - abs(dy)
    if width <= 0 or height <= 0:
        return out
    out[dst_y0:dst_y0 + height, dst_x0:dst_x0 + width] = image[src_y0:src_y0 + height, src_x0:src_x0 + width]
    return out


def _center_by_mass(image: np.ndarray) -> np.ndarray:
    cx, cy = _center_of_mass(image)
    target = 13.5
    dx = int(round(target - cx))
    dy = int(round(target - cy))
    shifted = _shift(image, dx, dy)
    # If ink was clipped, keep the unshifted placement rather than inventing pixels.
    if shifted.sum() + 1e-3 < image.sum():
        return image
    return shifted


def inspect_ink(gray: np.ndarray) -> dict:
    ink_mask = gray > FOREGROUND_THRESHOLD
    ink_pixels = int(ink_mask.sum())
    ink_mass = float(gray[ink_mask].sum()) if ink_pixels else 0.0
    box = _bbox(gray)
    return {
        'ink_pixels': ink_pixels,
        'ink_mass': ink_mass,
        'bbox': box,
        'max': float(gray.max()) if gray.size else 0.0,
    }


def validate_gray(gray: np.ndarray) -> str | None:
    if gray.size == 0 or not np.isfinite(gray).all():
        return 'The canvas image contains invalid pixel values.'
    stats = inspect_ink(gray)
    if stats['bbox'] is None or stats['ink_pixels'] < MIN_INK_PIXELS or stats['ink_mass'] < MIN_INK_MASS:
        return 'Draw a digit on the canvas before predicting.'
    return None


def preprocess_standard(gray: np.ndarray) -> np.ndarray:
    error = validate_gray(gray)
    if error:
        raise ValueError(error)
    x0, y0, x1, y1 = _bbox(gray)
    crop = gray[y0:y1 + 1, x0:x1 + 1]
    height, width = crop.shape
    scale = TARGET_CONTENT / max(height, width)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    resized = bilinear_resize(crop, new_h, new_w)
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    centered = _center_by_mass(canvas)
    return np.clip(centered, 0.0, 255.0)


def preprocess_basic(gray: np.ndarray) -> np.ndarray:
    error = validate_gray(gray)
    if error:
        raise ValueError(error)
    return np.clip(bilinear_resize(gray, 28, 28), 0.0, 255.0)


def to_model_input(image_28: np.ndarray) -> np.ndarray:
    if image_28.shape != (28, 28):
        raise ValueError('Expected a 28x28 image')
    flat = (image_28.astype(np.float32) / 255.0).reshape(784)
    if not np.isfinite(flat).all():
        raise ValueError('Normalized input contains non-finite values')
    return flat


def preprocess_rgba(rgba: np.ndarray, mode: str = 'standard') -> dict:
    gray = rgba_to_gray(rgba)
    preview = preprocess_standard(gray) if mode == 'standard' else preprocess_basic(gray)
    vector = to_model_input(preview)
    return {
        'gray': gray,
        'preview': preview,
        'input': vector,
        'bbox': _bbox(gray),
    }
