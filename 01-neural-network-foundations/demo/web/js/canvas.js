/** High-resolution drawing surface with pointer, undo and HiDPI support. */

export class DrawingCanvas {
  constructor(canvas, { onStrokeEnd, onChange } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.onStrokeEnd = onStrokeEnd;
    this.onChange = onChange;
    this.brushSize = 18;
    this.strokes = [];
    this.current = null;
    this.drawing = false;
    this.cssSize = 560;
    this.dpr = 1;
    this._bind();
    this.resize();
  }

  _bind() {
    const canvas = this.canvas;
    canvas.addEventListener('pointerdown', (event) => this._pointerDown(event));
    canvas.addEventListener('pointermove', (event) => this._pointerMove(event));
    canvas.addEventListener('pointerup', (event) => this._pointerUp(event));
    canvas.addEventListener('pointercancel', (event) => this._pointerUp(event));
    canvas.addEventListener('pointerleave', (event) => {
      if (this.drawing && event.pointerType === 'mouse') this._pointerUp(event);
    });
    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    const parent = this.canvas.parentElement;
    const css = Math.max(240, Math.floor(parent.clientWidth));
    this.cssSize = css;
    this.dpr = Math.max(1, window.devicePixelRatio || 1);
    this.canvas.style.width = `${css}px`;
    this.canvas.style.height = `${css}px`;
    this.canvas.width = Math.round(css * this.dpr);
    this.canvas.height = Math.round(css * this.dpr);
    this.redraw();
  }

  setBrushSize(size) {
    this.brushSize = Number(size);
  }

  clear() {
    this.strokes = [];
    this.current = null;
    this.drawing = false;
    this.redraw();
    this.onChange?.();
  }

  undo() {
    if (!this.strokes.length) return false;
    this.strokes.pop();
    this.redraw();
    this.onChange?.();
    return true;
  }

  isEmpty() {
    return this.strokes.length === 0;
  }

  imageData() {
    return this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
  }

  redraw() {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, this.cssSize, this.cssSize);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#fff';
    ctx.fillStyle = '#fff';
    for (const stroke of this.strokes) {
      this._drawStroke(stroke);
    }
    if (this.current) this._drawStroke(this.current);
  }

  _drawStroke(stroke) {
    const ctx = this.ctx;
    const points = stroke.points;
    const width = stroke.size;
    if (!points.length) return;
    ctx.lineWidth = width;
    if (points.length === 1) {
      ctx.beginPath();
      ctx.arc(points[0].x, points[0].y, width / 2, 0, Math.PI * 2);
      ctx.fill();
      return;
    }
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length - 1; i += 1) {
      const midX = (points[i].x + points[i + 1].x) / 2;
      const midY = (points[i].y + points[i + 1].y) / 2;
      ctx.quadraticCurveTo(points[i].x, points[i].y, midX, midY);
    }
    const last = points[points.length - 1];
    ctx.lineTo(last.x, last.y);
    ctx.stroke();
  }

  _point(event) {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.cssSize / rect.width;
    const scaleY = this.cssSize / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  _pointerDown(event) {
    if (event.button !== undefined && event.button !== 0 && event.pointerType === 'mouse') return;
    event.preventDefault();
    try {
      this.canvas.setPointerCapture(event.pointerId);
    } catch (_) {
      // Synthetic or already-released pointers can reject capture; drawing still continues.
    }
    this.drawing = true;
    this.current = { size: this.brushSize, points: [this._point(event)] };
    this.redraw();
  }

  _pointerMove(event) {
    if (!this.drawing || !this.current) return;
    event.preventDefault();
    const point = this._point(event);
    const last = this.current.points[this.current.points.length - 1];
    const dx = point.x - last.x;
    const dy = point.y - last.y;
    if ((dx * dx + dy * dy) < 0.4) return;
    this.current.points.push(point);
    this.redraw();
  }

  _pointerUp(event) {
    if (!this.drawing) return;
    event.preventDefault();
    this.drawing = false;
    if (this.current && this.current.points.length) {
      this.strokes.push(this.current);
    }
    this.current = null;
    this.redraw();
    this.onChange?.();
    this.onStrokeEnd?.();
  }
}
