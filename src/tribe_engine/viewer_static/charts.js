// Canvas line charts: shared playhead, crosshair tooltip, click-to-seek.

const PAD = { left: 46, right: 12, top: 10, bottom: 22 };
const LINE_WIDTH = 2;
const BAND_ALPHA = 0.12;
const Y_PADDING = 0.1;
const Y_TICK_TARGET = 4;
const X_TICK_TARGET = 8;
const DOT_RADIUS = 4;
const RING_WIDTH = 2;
const TOOLTIP_OFFSET = 14;
const FONT = '11px system-ui, -apple-system, "Segoe UI", sans-serif';
const MAX_PIXEL_RATIO = 2;

export class LineChart {
  // series: [{ id, label, colorVar, values }]; band: { lower, upper, colorVar } | null
  constructor(canvas, { xs, series, band = null, tooltip, onSeek }) {
    this.canvas = canvas;
    this.xs = xs;
    this.series = series;
    this.band = band;
    this.tooltip = tooltip;
    this.hidden = new Set();
    this.playhead = 0;
    this.hoverIndex = null;
    this.step = xs.length > 1 ? xs[1] - xs[0] : 1;
    this.readTheme();
    canvas.addEventListener("pointermove", (event) => this.hover(event));
    canvas.addEventListener("pointerleave", () => this.unhover());
    canvas.addEventListener("click", (event) => onSeek(this.timeAt(event)));
    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(canvas);
  }

  readTheme() {
    const style = getComputedStyle(this.canvas);
    const read = (name) => style.getPropertyValue(name).trim();
    this.theme = {
      grid: read("--grid"),
      axis: read("--axis"),
      muted: read("--text-muted"),
      primary: read("--text-primary"),
      surface: read("--surface-raised"),
    };
    this.colors = Object.fromEntries(this.series.map((s) => [s.id, read(s.colorVar)]));
    if (this.band) this.bandColor = read(this.band.colorVar);
  }

  setHidden(id, hidden) {
    if (hidden) this.hidden.add(id);
    else this.hidden.delete(id);
    this.draw();
  }

  setPlayhead(time) {
    this.playhead = time;
    this.draw();
  }

  visibleSeries() {
    return this.series.filter((s) => !this.hidden.has(s.id));
  }

  layout() {
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (this.canvas.width !== Math.round(width * ratio)) this.canvas.width = Math.round(width * ratio);
    if (this.canvas.height !== Math.round(height * ratio)) this.canvas.height = Math.round(height * ratio);
    const values = this.visibleSeries().flatMap((s) => s.values);
    if (this.band) values.push(...this.band.lower, ...this.band.upper);
    const [lo, hi] = values.length ? [Math.min(...values), Math.max(...values)] : [-1, 1];
    const pad = (hi - lo || 1) * Y_PADDING;
    const yTicks = niceTicks(lo - pad, hi + pad, Y_TICK_TARGET);
    return {
      ratio,
      width,
      height,
      yTicks,
      yMin: yTicks[0],
      yMax: yTicks[yTicks.length - 1],
      xMin: this.xs[0],
      xMax: this.xs[this.xs.length - 1] + this.step,
      plot: { left: PAD.left, right: width - PAD.right, top: PAD.top, bottom: height - PAD.bottom },
    };
  }

  draw() {
    if (!this.canvas.clientWidth) return;
    const box = this.layout();
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(box.ratio, 0, 0, box.ratio, 0, 0);
    ctx.clearRect(0, 0, box.width, box.height);
    const x = (t) => box.plot.left + ((t - box.xMin) / (box.xMax - box.xMin)) * (box.plot.right - box.plot.left);
    const y = (v) => box.plot.bottom - ((v - box.yMin) / (box.yMax - box.yMin)) * (box.plot.bottom - box.plot.top);
    this.drawAxes(ctx, box, x, y);
    if (this.band) this.drawBand(ctx, x, y);
    for (const s of this.visibleSeries()) this.drawLine(ctx, s.values, this.colors[s.id], x, y);
    this.drawPlayhead(ctx, box, x);
    if (this.hoverIndex !== null) this.drawCrosshair(ctx, box, x, y);
  }

  drawAxes(ctx, box, x, y) {
    ctx.font = FONT;
    ctx.lineWidth = 1;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (const tick of box.yTicks) {
      const py = Math.round(y(tick)) + 0.5;
      ctx.strokeStyle = tick === 0 ? this.theme.axis : this.theme.grid;
      line(ctx, box.plot.left, py, box.plot.right, py);
      ctx.fillStyle = this.theme.muted;
      ctx.fillText(formatTick(tick), box.plot.left - 8, py);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const tick of niceTicks(box.xMin, box.xMax, X_TICK_TARGET)) {
      if (tick < box.xMin || tick > box.xMax) continue;
      ctx.fillText(`${formatTick(tick)}s`, x(tick), box.plot.bottom + 6);
    }
  }

  drawBand(ctx, x, y) {
    const { lower, upper } = this.band;
    ctx.beginPath();
    this.xs.forEach((t, i) => ctx.lineTo(x(t), y(upper[i])));
    for (let i = this.xs.length - 1; i >= 0; i -= 1) ctx.lineTo(x(this.xs[i]), y(lower[i]));
    ctx.closePath();
    ctx.globalAlpha = BAND_ALPHA;
    ctx.fillStyle = this.bandColor;
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  drawLine(ctx, values, color, x, y) {
    ctx.beginPath();
    this.xs.forEach((t, i) => ctx.lineTo(x(t), y(values[i])));
    ctx.lineWidth = LINE_WIDTH;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  drawPlayhead(ctx, box, x) {
    const px = Math.round(x(Math.min(Math.max(this.playhead, box.xMin), box.xMax))) + 0.5;
    ctx.strokeStyle = this.theme.primary;
    ctx.lineWidth = 1.5;
    line(ctx, px, box.plot.top, px, box.plot.bottom);
  }

  drawCrosshair(ctx, box, x, y) {
    const i = this.hoverIndex;
    const px = Math.round(x(this.xs[i])) + 0.5;
    ctx.strokeStyle = this.theme.muted;
    ctx.lineWidth = 1;
    line(ctx, px, box.plot.top, px, box.plot.bottom);
    for (const s of this.visibleSeries()) {
      ctx.beginPath();
      ctx.arc(px, y(s.values[i]), DOT_RADIUS, 0, Math.PI * 2);
      ctx.fillStyle = this.colors[s.id];
      ctx.fill();
      ctx.lineWidth = RING_WIDTH;
      ctx.strokeStyle = this.theme.surface;
      ctx.stroke();
    }
  }

  timeAt(event) {
    const rect = this.canvas.getBoundingClientRect();
    const box = this.layout();
    const fraction = (event.clientX - rect.left - box.plot.left) / (box.plot.right - box.plot.left);
    return Math.min(Math.max(box.xMin + fraction * (box.xMax - box.xMin), box.xMin), box.xMax);
  }

  hover(event) {
    const time = this.timeAt(event);
    this.hoverIndex = Math.min(Math.max(Math.round((time - this.xs[0]) / this.step), 0), this.xs.length - 1);
    this.draw();
    this.showTooltip(event);
  }

  unhover() {
    this.hoverIndex = null;
    this.tooltip.hidden = true;
    this.draw();
  }

  showTooltip(event) {
    const i = this.hoverIndex;
    const rows = this.visibleSeries()
      .map((s) => ({ label: s.label, value: s.values[i], color: this.colors[s.id] }))
      .sort((a, b) => b.value - a.value);
    if (this.band) {
      rows.push({ label: "± 1 SD", value: (this.band.upper[i] - this.band.lower[i]) / 2, color: null });
    }
    this.tooltip.replaceChildren(textElement("div", "tt-time", `${this.xs[i].toFixed(0)} s`));
    for (const row of rows) {
      const element = document.createElement("div");
      element.className = "tt-row";
      const key = document.createElement("span");
      key.className = "key";
      key.style.background = row.color ?? "transparent";
      element.append(key, textElement("span", "tt-value", formatValue(row.value)), textElement("span", "tt-label", row.label));
      this.tooltip.append(element);
    }
    this.tooltip.hidden = false;
    const panel = this.tooltip.offsetParent ?? document.body;
    const panelRect = panel.getBoundingClientRect();
    const left = event.clientX - panelRect.left + TOOLTIP_OFFSET;
    const flip = left + this.tooltip.offsetWidth > panelRect.width;
    this.tooltip.style.left = `${flip ? left - this.tooltip.offsetWidth - TOOLTIP_OFFSET * 2 : left}px`;
    this.tooltip.style.top = `${event.clientY - panelRect.top + TOOLTIP_OFFSET}px`;
  }

  destroy() {
    this.observer.disconnect();
  }
}

export function niceTicks(min, max, target) {
  const range = max - min || 1;
  const raw = range / target;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const normalized = raw / magnitude;
  const step = (normalized < 1.5 ? 1 : normalized < 3 ? 2 : normalized < 7 ? 5 : 10) * magnitude;
  // Integer multiples of step, so float drift never leaves a "-0.00" tick.
  const ticks = [];
  for (let k = Math.floor(min / step); k * step <= max + step * 1e-9; k += 1) {
    ticks.push(Number((k * step).toPrecision(12)));
  }
  if (ticks[ticks.length - 1] < max) ticks.push(Number((ticks[ticks.length - 1] + step).toPrecision(12)));
  return ticks;
}

export function formatValue(value) {
  return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(3)}`;
}

function formatTick(value) {
  if (value === 0) return "0";
  return Math.abs(value) >= 1 ? String(Math.round(value * 10) / 10) : value.toFixed(2).replace(/\.?0+$/, "");
}

function line(ctx, x1, y1, x2, y2) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function textElement(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}
