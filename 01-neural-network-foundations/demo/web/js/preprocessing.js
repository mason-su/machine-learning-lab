/** Canvas-to-MNIST preprocessing. Training inputs are pixel/255, row-major 28x28. */

export const FOREGROUND_THRESHOLD = 12;
export const TARGET_CONTENT = 20;
export const MIN_INK_PIXELS = 4;
export const MIN_INK_MASS = 40;

export function rgbaToGray(data, width, height) {
  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i += 1, p += 4) {
    const alpha = data[p + 3] / 255;
    const r = data[p] * alpha;
    const g = data[p + 1] * alpha;
    const b = data[p + 2] * alpha;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  return gray;
}

function boundingBox(gray, width, height, threshold = FOREGROUND_THRESHOLD) {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let inkPixels = 0;
  let inkMass = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const value = gray[y * width + x];
      if (value > threshold) {
        inkPixels += 1;
        inkMass += value;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) {
    return { box: null, inkPixels, inkMass };
  }
  return { box: { minX, minY, maxX, maxY }, inkPixels, inkMass };
}

function bilinearResize(src, srcW, srcH, dstW, dstH) {
  const dst = new Float32Array(dstW * dstH);
  if (srcW === dstW && srcH === dstH) {
    dst.set(src);
    return dst;
  }
  for (let y = 0; y < dstH; y += 1) {
    const srcY = (y + 0.5) * srcH / dstH - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(srcY)));
    const y1 = Math.max(0, Math.min(srcH - 1, y0 + 1));
    const wy = srcY - Math.floor(srcY);
    const wyClamped = Math.max(0, Math.min(1, wy));
    for (let x = 0; x < dstW; x += 1) {
      const srcX = (x + 0.5) * srcW / dstW - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(srcX)));
      const x1 = Math.max(0, Math.min(srcW - 1, x0 + 1));
      const wx = srcX - Math.floor(srcX);
      const wxClamped = Math.max(0, Math.min(1, wx));
      const ia = src[y0 * srcW + x0];
      const ib = src[y0 * srcW + x1];
      const ic = src[y1 * srcW + x0];
      const id = src[y1 * srcW + x1];
      dst[y * dstW + x] = (
        ia * (1 - wyClamped) * (1 - wxClamped)
        + ib * (1 - wyClamped) * wxClamped
        + ic * wyClamped * (1 - wxClamped)
        + id * wyClamped * wxClamped
      );
    }
  }
  return dst;
}

function crop(gray, width, box) {
  const cropW = box.maxX - box.minX + 1;
  const cropH = box.maxY - box.minY + 1;
  const out = new Float32Array(cropW * cropH);
  for (let y = 0; y < cropH; y += 1) {
    const src = (box.minY + y) * width + box.minX;
    out.set(gray.subarray(src, src + cropW), y * cropW);
  }
  return { data: out, width: cropW, height: cropH };
}

function pasteCentered(resized, resW, resH) {
  const canvas = new Float32Array(28 * 28);
  const top = Math.floor((28 - resH) / 2);
  const left = Math.floor((28 - resW) / 2);
  for (let y = 0; y < resH; y += 1) {
    for (let x = 0; x < resW; x += 1) {
      const yy = top + y;
      const xx = left + x;
      if (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) {
        canvas[yy * 28 + xx] = resized[y * resW + x];
      }
    }
  }
  return canvas;
}

function centerOfMass(image) {
  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let y = 0; y < 28; y += 1) {
    for (let x = 0; x < 28; x += 1) {
      const value = image[y * 28 + x];
      mass += value;
      cx += x * value;
      cy += y * value;
    }
  }
  if (mass <= 0) {
    return { cx: 13.5, cy: 13.5, mass: 0 };
  }
  return { cx: cx / mass, cy: cy / mass, mass };
}

function shift(image, dx, dy) {
  const out = new Float32Array(28 * 28);
  for (let y = 0; y < 28; y += 1) {
    const srcY = y - dy;
    if (srcY < 0 || srcY >= 28) continue;
    for (let x = 0; x < 28; x += 1) {
      const srcX = x - dx;
      if (srcX < 0 || srcX >= 28) continue;
      out[y * 28 + x] = image[srcY * 28 + srcX];
    }
  }
  return out;
}

function massSum(image) {
  let total = 0;
  for (let i = 0; i < image.length; i += 1) total += image[i];
  return total;
}

function centerByMass(image) {
  const { cx, cy } = centerOfMass(image);
  const dx = Math.round(13.5 - cx);
  const dy = Math.round(13.5 - cy);
  const shifted = shift(image, dx, dy);
  if (massSum(shifted) + 1e-3 < massSum(image)) {
    return image;
  }
  return shifted;
}

function clip255(image) {
  const out = new Float32Array(image.length);
  for (let i = 0; i < image.length; i += 1) {
    const value = image[i];
    if (!Number.isFinite(value)) {
      throw new Error('Preprocessing produced a non-finite pixel value.');
    }
    out[i] = Math.max(0, Math.min(255, value));
  }
  return out;
}

export function validateGray(gray, width, height) {
  if (!gray.length) {
    return 'The canvas image is empty.';
  }
  for (let i = 0; i < gray.length; i += 1) {
    if (!Number.isFinite(gray[i])) {
      return 'The canvas image contains invalid pixel values.';
    }
  }
  const stats = boundingBox(gray, width, height);
  if (!stats.box || stats.inkPixels < MIN_INK_PIXELS || stats.inkMass < MIN_INK_MASS) {
    return 'Draw a digit on the canvas before predicting.';
  }
  return null;
}

export function preprocessGray(gray, width, height, mode = 'standard') {
  const error = validateGray(gray, width, height);
  if (error) {
    return { ok: false, error };
  }
  const stats = boundingBox(gray, width, height);
  let preview;
  if (mode === 'basic') {
    preview = bilinearResize(gray, width, height, 28, 28);
  } else {
    const cropped = crop(gray, width, stats.box);
    const scale = TARGET_CONTENT / Math.max(cropped.width, cropped.height);
    const newW = Math.max(1, Math.round(cropped.width * scale));
    const newH = Math.max(1, Math.round(cropped.height * scale));
    const resized = bilinearResize(cropped.data, cropped.width, cropped.height, newW, newH);
    preview = centerByMass(pasteCentered(resized, newW, newH));
  }
  preview = clip255(preview);
  const input = new Float32Array(784);
  for (let i = 0; i < 784; i += 1) {
    input[i] = preview[i] / 255;
  }
  return {
    ok: true,
    preview,
    input,
    bbox: stats.box,
    mode,
  };
}

export function preprocessImageData(imageData, mode = 'standard') {
  const gray = rgbaToGray(imageData.data, imageData.width, imageData.height);
  return preprocessGray(gray, imageData.width, imageData.height, mode);
}
