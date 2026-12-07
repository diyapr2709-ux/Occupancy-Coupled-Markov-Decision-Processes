"use strict";
/* OC-MDP Lab front end. Hash-routed tabs; every number shown comes from the JSON API, and charts are SVG drawn here. */

// Series hues in fixed order, validated against the card surface #ffffff and the page #f4f8fd with the dataviz palette validator.
const PALETTE = ["#1f7a4d", "#2563b8", "#b0601c", "#7a5aa0", "#b8354f", "#00879f", "#7d6a00", "#a33a9c"];
const SURFACE = "#ffffff";
const NEUTRAL = "#c9dcf4";
// Ordered green ramp (validated, light to dark) for quantities with an order, and the diverging classes for differences.
const RAMP = ["#7db08f", "#5f9a74", "#44845c", "#2d6e47", "#1c5a37", "#0f4528"];
const SVGNS = "http://www.w3.org/2000/svg";

/* ------------------------------------------------------------------ DOM helpers */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svgEl(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value == null) continue;
    if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  if (parent) parent.append(node);
  return node;
}

const clear = (node) => node.replaceChildren();
const byId = (id) => document.getElementById(id);

/* ------------------------------------------------------------------ formatting */

function fmt(value, digits = 4) {
  return value == null || !Number.isFinite(Number(value)) ? "not measured" : Number(value).toFixed(digits);
}
function fmtSig(value, digits = 4) {
  return value == null || !Number.isFinite(Number(value)) ? "not measured" : Number(Number(value).toPrecision(digits)).toString();
}
function fmtInterval(lo, hi, digits = 4, f = fmt) {
  return `[${f(lo, digits)}, ${f(hi, digits)}]`;
}
function fmtSigned(value, digits = 4) {
  if (value == null || !Number.isFinite(value)) return "not measured";
  return (value < 0 ? "−" : "+") + Math.abs(value).toFixed(digits);
}
/* A paired difference in failure (lower is better): green when the interval lies below zero, warm when above, neutral when it includes zero. */
function deltaClass(mean, lo, hi) {
  if (![mean, lo, hi].every(Number.isFinite) || (lo <= 0 && hi >= 0)) return "neutral";
  const strong = Math.abs(mean) >= 0.02;
  return mean < 0 ? (strong ? "better-2" : "better-1") : (strong ? "worse-2" : "worse-1");
}
function points(value, digits = null) {
  if (value == null || !Number.isFinite(value)) return "not measured";
  const v = Math.abs(value * 100);
  return `${value < 0 ? "−" : "+"}${v.toFixed(digits ?? (v > 0 && v < 0.1 ? 3 : 2))}`;
}
function deltaChip(mean, lo, hi) {
  return el("span", { class: `delta ${deltaClass(mean, lo, hi)}`, text: points(mean) });
}
function divergingKey(node) {
  clear(node);
  for (const [cls, text] of [["better-2", "lower failure, interval excludes 0"], ["neutral", "interval includes 0"], ["worse-2", "higher failure, interval excludes 0"]]) {
    node.append(el("span", { class: "legend-item" }, el("span", { class: `delta ${cls}`, style: "min-width:18px;height:12px;padding:0", text: "" }), text));
  }
}
function when(seconds) {
  if (!Number.isFinite(seconds)) return "";
  const d = new Date(seconds * 1000);
  return `${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}`;
}

function levelText(level) {
  return `${+(level * 100).toFixed(1)}%`;
}
function tickFormatter(step) {
  const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
  return (v) => (Math.abs(v) < step / 1e6 ? 0 : v).toFixed(decimals);
}

/* ------------------------------------------------------------------ API */

async function getJSON(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `${response.status} ${response.statusText}`);
  return body;
}

function showMessage(id, text, isError = false) {
  const node = byId(id);
  node.textContent = text;
  node.classList.toggle("error", isError);
  node.hidden = !text;
}

/* ------------------------------------------------------------------ tooltip */

const Tooltip = {
  node: null,
  fill(spec) {
    const node = this.node || (this.node = byId("tooltip"));
    clear(node);
    if (spec.title) node.append(el("div", { class: "tt-title", text: spec.title }));
    for (const row of spec.rows || []) {
      node.append(
        el("div", { class: "tt-row" },
          row.color ? el("span", { class: row.kind === "rect" ? "key-rect" : "key-line", style: `background:${row.color}` }) : null,
          el("span", { class: "tt-value", text: row.value }),
          row.label ? el("span", { class: "tt-label", text: row.label }) : null),
      );
    }
    for (const note of [].concat(spec.notes || [])) node.append(el("div", { class: "tt-note", text: note }));
    node.hidden = false;
    return node;
  },
  place(x, y) {
    const node = this.node;
    const rect = node.getBoundingClientRect();
    let left = x + 14;
    let top = y + 14;
    if (left + rect.width > window.innerWidth - 8) left = Math.max(8, x - rect.width - 14);
    if (top + rect.height > window.innerHeight - 8) top = Math.max(8, y - rect.height - 14);
    node.style.left = `${left}px`;
    node.style.top = `${top}px`;
  },
  show(event, spec) {
    this.fill(spec);
    this.place(event.clientX, event.clientY);
  },
  showAt(element, spec) {
    this.fill(spec);
    const rect = element.getBoundingClientRect();
    this.place(rect.left, rect.bottom);
  },
  hide() {
    if (this.node) this.node.hidden = true;
  },
};

function attachTip(node, specFn) {
  node.addEventListener("pointermove", (event) => Tooltip.show(event, specFn()));
  node.addEventListener("pointerleave", () => Tooltip.hide());
  node.addEventListener("focus", () => Tooltip.showAt(node, specFn()));
  node.addEventListener("blur", () => Tooltip.hide());
}

/* ------------------------------------------------------------------ scales and axes */

function linear(d0, d1, r0, r1) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  const f = (v) => r0 + (v - d0) * k;
  f.invert = (p) => (k === 0 ? d0 : d0 + (p - r0) / k);
  return f;
}

function niceTicks(lo, hi, count = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { ticks: [0, 1], lo: 0, hi: 1, step: 1 };
  if (!(hi > lo)) {
    const pad = Math.abs(lo) * 0.05 || 0.01;
    lo -= pad;
    hi += pad;
  }
  const raw = (hi - lo) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const ratio = raw / magnitude;
  const step = (ratio >= 7.5 ? 10 : ratio >= 3.5 ? 5 : ratio >= 1.5 ? 2 : 1) * magnitude;
  const start = Math.floor(lo / step + 1e-9) * step;
  const end = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let v = start; v <= end + step / 2; v += step) ticks.push(Number(v.toFixed(12)));
  return { ticks, lo: start, hi: end, step };
}

function frame(container, height, margin, label) {
  clear(container);
  const width = Math.max(260, Math.floor(container.getBoundingClientRect().width) || 600);
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img", "aria-label": label });
  container.append(svg);
  return { svg, width, height, x0: margin.left, x1: width - margin.right, y0: margin.top, y1: height - margin.bottom };
}

function drawYAxis(F, y, ticks, format, title) {
  for (const t of ticks) {
    const py = Math.round(y(t)) + 0.5;
    svgEl("line", { class: "grid", x1: F.x0, x2: F.x1, y1: py, y2: py }, F.svg);
    svgEl("text", { x: F.x0 - 6, y: py + 4, "text-anchor": "end", text: format(t) }, F.svg);
  }
  if (title) {
    svgEl("text", { class: "axis-title", x: 12, y: (F.y0 + F.y1) / 2, "text-anchor": "middle",
      transform: `rotate(-90 12 ${(F.y0 + F.y1) / 2})`, text: title }, F.svg);
  }
}

function drawXAxis(F, x, ticks, format, title) {
  svgEl("line", { class: "axis", x1: F.x0, x2: F.x1, y1: F.y1 + 0.5, y2: F.y1 + 0.5 }, F.svg);
  for (const t of ticks) {
    const px = x(t);
    if (px < F.x0 - 1 || px > F.x1 + 1) continue;
    svgEl("text", { x: px, y: F.y1 + 16, "text-anchor": "middle", text: format(t) }, F.svg);
  }
  if (title) svgEl("text", { class: "axis-title", x: (F.x0 + F.x1) / 2, y: F.height - 4, "text-anchor": "middle", text: title }, F.svg);
}

function legend(container, items, kind = "line") {
  clear(container);
  if (items.length < 2) return;
  for (const item of items) {
    container.append(el("span", { class: "legend-item" },
      el("span", { class: kind === "rect" ? "key-rect" : "key-line", style: `background:${item.color}${kind === "rect" ? ";opacity:0.75" : ""}` }),
      item.label));
  }
}

/* Labels at the right end of each series; dropped entirely when two would collide, leaving the legend to carry identity. */
function directLabels(F, labels) {
  const sorted = [...labels].sort((a, b) => a.y - b.y);
  for (let i = 1; i < sorted.length; i += 1) if (sorted[i].y - sorted[i - 1].y < 13) return;
  for (const label of sorted) {
    svgEl("line", { x1: label.x + 6, x2: label.x + 12, y1: label.y, y2: label.y, stroke: label.color, "stroke-width": 2 }, F.svg);
    const text = svgEl("text", { class: "label-ink", x: label.x + 16, y: label.y + 4, text: label.text }, F.svg);
    fitText(text, F.width - label.x - 18);
  }
}

function fitText(node, maxWidth) {
  if (!node.getComputedTextLength) return;
  let text = node.textContent;
  while (text.length > 3 && node.getComputedTextLength() > maxWidth) {
    text = text.slice(0, -2);
    node.textContent = `${text}…`;
  }
}

/* ------------------------------------------------------------------ line chart with bands or whiskers and a crosshair */

function lineChart(container, cfg) {
  const narrow = container.getBoundingClientRect().width < 520;
  const direct = cfg.directLabels && cfg.series.length <= 4 && !narrow;
  const margin = { top: 12, right: direct ? 150 : 16, bottom: 40, left: 58 };
  const F = frame(container, cfg.height || 280, margin, cfg.ariaLabel);
  const bound = (v) => Math.min(cfg.yMax ?? Infinity, Math.max(cfg.yMin ?? -Infinity, v));
  const all = cfg.series.flatMap((s) => s.points).map((p) => ({ ...p, lo: bound(p.lo), hi: bound(p.hi) }));
  cfg = { ...cfg, series: cfg.series.map((s) => ({ ...s, points: s.points.map((p) => ({ ...p, lo: bound(p.lo), hi: bound(p.hi) })) })) };
  if (!all.length) return;
  const ys = all.flatMap((p) => [p.y, p.lo, p.hi]).filter(Number.isFinite);
  const yt = niceTicks(Math.max(cfg.yMin ?? -Infinity, Math.min(...ys)), Math.min(cfg.yMax ?? Infinity, Math.max(...ys)), 5);
  const y = linear(yt.lo, yt.hi, F.y1, F.y0);
  const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  const [xMin, xMax] = cfg.xDomain || [xs[0], xs[xs.length - 1]];
  const pad = cfg.whiskers ? (xMax - xMin) * 0.04 || 0.5 : 0;
  const x = linear(xMin - pad, xMax + pad, F.x0, F.x1);
  drawYAxis(F, y, yt.ticks, cfg.yFormat || tickFormatter(yt.step), cfg.yTitle);
  const xTicks = cfg.xTicks || niceTicks(xMin, xMax, narrow ? 4 : 8).ticks.filter((t) => t >= xMin && t <= xMax);
  drawXAxis(F, x, xTicks, cfg.xFormat || ((t) => String(t)), cfg.xTitle);
  const upto = cfg.upto ?? Infinity;
  const dodge = cfg.whiskers ? Math.min(6, (F.x1 - F.x0) / (xs.length * cfg.series.length * 3)) : 0;
  const ends = [];
  cfg.series.forEach((series, si) => {
    const shown = series.points.filter((p) => p.x <= upto && Number.isFinite(p.y));
    if (!shown.length) return;
    const offset = cfg.whiskers ? (si - (cfg.series.length - 1) / 2) * dodge : 0;
    const px = (p) => x(p.x) + offset;
    if (cfg.bands && shown.length > 1) {
      const upper = shown.map((p) => `${px(p)},${y(p.hi)}`);
      const lower = shown.map((p) => `${px(p)},${y(p.lo)}`).reverse();
      svgEl("polygon", { points: [...upper, ...lower].join(" "), fill: series.color, opacity: 0.12 }, F.svg);
    }
    svgEl("polyline", { points: shown.map((p) => `${px(p)},${y(p.y)}`).join(" "), fill: "none", stroke: series.color,
      "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, F.svg);
    if (cfg.whiskers) {
      for (const p of shown) {
        svgEl("line", { class: "whisker", x1: px(p), x2: px(p), y1: y(p.lo), y2: y(p.hi) }, F.svg);
        for (const v of [p.lo, p.hi]) svgEl("line", { class: "whisker", x1: px(p) - 3, x2: px(p) + 3, y1: y(v), y2: y(v) }, F.svg);
        svgEl("circle", { cx: px(p), cy: y(p.y), r: 4, fill: series.color, stroke: SURFACE, "stroke-width": 2 }, F.svg);
      }
    } else {
      const last = shown[shown.length - 1];
      svgEl("circle", { cx: px(last), cy: y(last.y), r: 4, fill: series.color, stroke: SURFACE, "stroke-width": 2 }, F.svg);
    }
    const last = shown[shown.length - 1];
    ends.push({ x: x(xMax), y: y(last.y), color: series.color, text: series.label });
  });
  if (direct) directLabels(F, ends);
  if (cfg.cursor != null && Number.isFinite(cfg.cursor)) {
    const cx = x(Math.min(Math.max(cfg.cursor, xMin), xMax));
    svgEl("line", { class: "cursor", x1: cx, x2: cx, y1: F.y0, y2: F.y1 }, F.svg);
  }
  const layer = svgEl("g", {}, F.svg);
  const hit = svgEl("rect", { class: "hit", x: F.x0, y: F.y0, width: F.x1 - F.x0, height: F.y1 - F.y0 }, F.svg);
  hit.addEventListener("pointermove", (event) => {
    const box = F.svg.getBoundingClientRect();
    const scale = F.width / box.width;
    const target = x.invert((event.clientX - box.left) * scale);
    const candidates = xs.filter((v) => v <= upto);
    if (!candidates.length) return;
    const nearest = candidates.reduce((a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a));
    clear(layer);
    svgEl("line", { class: "crosshair", x1: x(nearest), x2: x(nearest), y1: F.y0, y2: F.y1 }, layer);
    const rows = [];
    cfg.series.forEach((series) => {
      const p = series.points.find((q) => q.x === nearest);
      if (!p) return;
      svgEl("circle", { cx: x(p.x), cy: y(p.y), r: 4, fill: series.color, stroke: SURFACE, "stroke-width": 2 }, layer);
      const value = cfg.valueFormat ? cfg.valueFormat(p.y) : fmt(p.y);
      const ci = Number.isFinite(p.lo) ? ` ${fmtInterval(p.lo, p.hi, 4, cfg.valueFormat ? (v) => cfg.valueFormat(v) : fmt)}` : "";
      rows.push({ color: series.color, value: value + ci, label: series.label, sort: p.y });
    });
    rows.sort((a, b) => a.sort - b.sort);
    Tooltip.show(event, { title: cfg.tooltipTitle ? cfg.tooltipTitle(nearest) : String(nearest), rows, notes: cfg.tooltipNote });
  });
  hit.addEventListener("pointerleave", () => {
    clear(layer);
    Tooltip.hide();
  });
}

/* ------------------------------------------------------------------ horizontal bars or dots with whiskers */

function barChart(container, cfg) {
  const rowHeight = 46;
  const margin = { top: 6, right: 14, bottom: 36, left: 12 };
  const height = cfg.rows.length * rowHeight + margin.top + margin.bottom;
  const F = frame(container, height, margin, cfg.ariaLabel);
  const values = cfg.rows.flatMap((r) => [r.value, r.lo, r.hi]).filter(Number.isFinite);
  if (!values.length) return;
  const dot = cfg.mode === "dot";
  let lo = dot ? Math.min(...values) : Math.min(0, ...values);
  let hi = dot ? Math.max(...values) : Math.max(0, ...values);
  if (cfg.ref != null) {
    lo = Math.min(lo, cfg.ref);
    hi = Math.max(hi, cfg.ref);
  }
  if (dot) {
    const span = hi - lo || Math.abs(hi) * 0.1 || 0.01;
    lo -= span * 0.08;
    hi += span * 0.08;
  }
  const ticks = niceTicks(lo, hi, F.width < 500 ? 4 : 6);
  const labelRoom = 64;
  const x = linear(ticks.lo, ticks.hi, F.x0, F.x1 - labelRoom);
  const format = cfg.format || fmt;
  for (const t of ticks.ticks) {
    const px = Math.round(x(t)) + 0.5;
    svgEl("line", { class: "grid", x1: px, x2: px, y1: F.y0, y2: F.y1 }, F.svg);
  }
  drawXAxis(F, x, ticks.ticks, tickFormatter(ticks.step), cfg.xTitle);
  if (cfg.ref != null) svgEl("line", { class: "ref", x1: x(cfg.ref), x2: x(cfg.ref), y1: F.y0, y2: F.y1 }, F.svg);
  cfg.rows.forEach((row, i) => {
    const top = F.y0 + i * rowHeight;
    const cy = top + 28;
    const label = svgEl("text", { class: "label-ink", x: F.x0, y: top + 13, text: row.label }, F.svg);
    fitText(label, F.x1 - F.x0);
    const color = row.color || PALETTE[0];
    const group = svgEl("g", { class: "bar", tabindex: 0, role: "img", "aria-label": `${row.label}: ${format(row.value)}` }, F.svg);
    if (Number.isFinite(row.value)) {
      if (dot) {
        svgEl("circle", { cx: x(row.value), cy, r: 5, fill: color, stroke: SURFACE, "stroke-width": 2 }, group);
      } else {
        const x0 = x(0);
        const x1 = x(row.value);
        const thick = 16;
        const r = Math.min(4, Math.abs(x1 - x0));
        const dir = x1 >= x0 ? 1 : -1;
        const end = x1 - dir * r;
        const d = `M${x0},${cy - thick / 2} H${end} q${dir * r},0 ${dir * r},${r} V${cy + thick / 2 - r} q0,${r} ${-dir * r},${r} H${x0} Z`;
        svgEl("path", { d, fill: color, opacity: 0.85 }, group);
      }
    }
    if (Number.isFinite(row.lo) && Number.isFinite(row.hi)) {
      svgEl("line", { class: "whisker", x1: x(row.lo), x2: x(row.hi), y1: cy, y2: cy }, group);
      for (const v of [row.lo, row.hi]) svgEl("line", { class: "whisker", x1: x(v), x2: x(v), y1: cy - 5, y2: cy + 5 }, group);
    }
    const tip = Math.max(...[row.value, row.hi].filter(Number.isFinite).map(x));
    svgEl("text", { class: "label-ink", x: tip + 8, y: cy + 4, text: format(row.value) }, group);
    const hit = svgEl("rect", { class: "hit", x: F.x0, y: top, width: F.x1 - F.x0, height: rowHeight }, group);
    hit.setAttribute("pointer-events", "all");
    attachTip(group, () => row.tip);
  });
}

/* ------------------------------------------------------------------ stacked areas */

function stackedArea(container, cfg) {
  const margin = { top: 12, right: 16, bottom: 40, left: 58 };
  const F = frame(container, cfg.height || 280, margin, cfg.ariaLabel);
  const n = cfg.x.length;
  if (!n) return;
  const y = linear(0, 1, F.y1, F.y0);
  const x = linear(cfg.x[0], cfg.x[n - 1], F.x0, F.x1);
  drawYAxis(F, y, [0, 0.25, 0.5, 0.75, 1], (t) => t.toFixed(2), cfg.yTitle);
  drawXAxis(F, x, niceTicks(cfg.x[0], cfg.x[n - 1], F.width < 500 ? 4 : 8).ticks.filter((t) => t <= cfg.x[n - 1]), String, cfg.xTitle);
  const upto = cfg.upto ?? Infinity;
  const idx = cfg.x.map((v, i) => i).filter((i) => cfg.x[i] <= upto);
  if (!idx.length) return;
  const base = new Array(n).fill(0);
  const bounds = cfg.layers.map((layer) => {
    const lower = base.slice();
    layer.values.forEach((v, i) => { base[i] += v; });
    return { lower, upper: base.slice() };
  });
  cfg.layers.forEach((layer, k) => {
    const { lower, upper } = bounds[k];
    const top = idx.map((i) => `${x(cfg.x[i])},${y(Math.min(1, upper[i]))}`);
    const bottom = idx.map((i) => `${x(cfg.x[i])},${y(Math.min(1, lower[i]))}`).reverse();
    svgEl("polygon", { points: [...top, ...bottom].join(" "), fill: layer.color, opacity: 0.45 }, F.svg);
  });
  bounds.slice(0, -1).forEach(({ upper }) => {
    svgEl("polyline", { points: idx.map((i) => `${x(cfg.x[i])},${y(Math.min(1, upper[i]))}`).join(" "), fill: "none",
      stroke: SURFACE, "stroke-width": 2 }, F.svg);
  });
  const last = idx[idx.length - 1];
  cfg.layers.forEach((layer, k) => {
    const { lower, upper } = bounds[k];
    const thickness = y(lower[last]) - y(upper[last]);
    if (thickness >= 16 && x(cfg.x[last]) - F.x0 > 90) {
      const text = svgEl("text", { class: "label-ink", x: x(cfg.x[last]) - 6, y: (y(lower[last]) + y(upper[last])) / 2 + 4,
        "text-anchor": "end", text: layer.short || layer.label }, F.svg);
      fitText(text, x(cfg.x[last]) - F.x0 - 12);
    }
  });
  if (cfg.cursor != null) svgEl("line", { class: "cursor", x1: x(cfg.cursor), x2: x(cfg.cursor), y1: F.y0, y2: F.y1 }, F.svg);
  const layerG = svgEl("g", {}, F.svg);
  const hit = svgEl("rect", { class: "hit", x: F.x0, y: F.y0, width: F.x1 - F.x0, height: F.y1 - F.y0 }, F.svg);
  hit.addEventListener("pointermove", (event) => {
    const box = F.svg.getBoundingClientRect();
    const target = x.invert((event.clientX - box.left) * (F.width / box.width));
    const i = idx.reduce((a, b) => (Math.abs(cfg.x[b] - target) < Math.abs(cfg.x[a] - target) ? b : a));
    clear(layerG);
    svgEl("line", { class: "crosshair", x1: x(cfg.x[i]), x2: x(cfg.x[i]), y1: F.y0, y2: F.y1 }, layerG);
    Tooltip.show(event, cfg.tooltip(i));
  });
  hit.addEventListener("pointerleave", () => {
    clear(layerG);
    Tooltip.hide();
  });
}

/* ------------------------------------------------------------------ scatter against y = x with a relative band */

function scatter(container, cfg) {
  const width = Math.max(260, container.getBoundingClientRect().width || 600);
  const height = Math.min(440, Math.max(300, width * 0.62));
  const margin = { top: 14, right: 20, bottom: 42, left: 70 };
  const F = frame(container, height, margin, cfg.ariaLabel);
  const values = cfg.points.flatMap((p) => [p.x, p.y]);
  if (!values.length) return;
  const t = niceTicks(Math.min(...values), Math.max(...values), 5);
  const x = linear(t.lo, t.hi, F.x0, F.x1);
  const y = linear(t.lo, t.hi, F.y1, F.y0);
  const format = tickFormatter(t.step);
  drawYAxis(F, y, t.ticks, format, cfg.yTitle);
  drawXAxis(F, x, F.width < 500 ? t.ticks.filter((_, i) => i % 2 === 0) : t.ticks, format, cfg.xTitle);
  const clipId = `clip-${Math.random().toString(36).slice(2)}`;
  const clip = svgEl("clipPath", { id: clipId }, svgEl("defs", {}, F.svg));
  svgEl("rect", { x: F.x0, y: F.y0, width: F.x1 - F.x0, height: F.y1 - F.y0 }, clip);
  const g = svgEl("g", { "clip-path": `url(#${clipId})` }, F.svg);
  const m = cfg.band;
  if (Number.isFinite(m)) {
    const corners = [[t.lo, (1 - m) * t.lo], [t.hi, (1 - m) * t.hi], [t.hi, (1 + m) * t.hi], [t.lo, (1 + m) * t.lo]];
    svgEl("polygon", { points: corners.map(([a, b]) => `${x(a)},${y(b)}`).join(" "), fill: NEUTRAL, opacity: 0.4 }, g);
  }
  svgEl("line", { x1: x(t.lo), y1: y(t.lo), x2: x(t.hi), y2: y(t.hi), stroke: "#1d2433", "stroke-width": 1.25 }, g);
  for (const p of cfg.points) {
    svgEl("circle", { cx: x(p.x), cy: y(p.y), r: 4.5, fill: PALETTE[0], stroke: SURFACE, "stroke-width": 2 }, F.svg);
  }
  for (const p of cfg.points) {
    const hit = svgEl("circle", { class: "hit", cx: x(p.x), cy: y(p.y), r: 12, tabindex: 0 }, F.svg);
    attachTip(hit, () => p.tip);
  }
  const labelX = x(t.lo + (t.hi - t.lo) * 0.08);
  svgEl("text", { class: "label-ink", x: labelX + 4, y: y(t.lo + (t.hi - t.lo) * 0.08) - 8, text: "y = x" }, F.svg);
  if (cfg.bandLabel) {
    const box = svgEl("g", {}, F.svg);
    svgEl("rect", { x: F.x1 - 150, y: F.y1 - 26, width: 12, height: 12, rx: 3, fill: NEUTRAL, opacity: 0.6 }, box);
    svgEl("text", { class: "label-ink", x: F.x1 - 132, y: F.y1 - 16, text: cfg.bandLabel }, box);
  }
}

/* ------------------------------------------------------------------ tables */

function table(columns, rows) {
  return el("table", { class: "data" },
    el("thead", {}, el("tr", {}, columns.map((c) => el("th", { class: c.num ? "num" : null, scope: "col", text: c.label })))),
    el("tbody", {}, rows.map((row) => el("tr", {}, columns.map((c) => {
      const value = row[c.key];
      return el("td", { class: c.num ? "num" : null }, value instanceof Node ? value : String(value ?? ""));
    })))));
}

function valueCell(value, lo, hi, digits = 4) {
  return el("span", {}, fmt(value, digits), el("span", { class: "ci", text: fmtInterval(lo, hi, digits) }));
}

function swatch(color, label, kind = "line") {
  return el("span", { class: "swatch-cell" }, el("span", { class: kind === "rect" ? "key-rect" : "key-line", style: `background:${color}` }), label);
}

/* ------------------------------------------------------------------ routing */

const TABS = { sim: "tab-sim", board: "tab-board", caps: "tab-caps" };
let currentTab = null;

function route() {
  const tab = (location.hash || "#sim").slice(1).split("?")[0];
  currentTab = TABS[tab] ? tab : "sim";
  for (const [key, id] of Object.entries(TABS)) byId(id).hidden = key !== currentTab;
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.dataset.tab === currentTab) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  Tooltip.hide();
  if (currentTab === "sim") Sim.show();
  if (currentTab === "board") Board.show();
  if (currentTab === "caps") Caps.show();
}

/* ------------------------------------------------------------------ plain-language counterfactuals */

/* The "what if" in everyday words, from the changed parameter and its value against the current one. */
function whatIf(r) {
  const up = r.value > r.baseline_value;
  switch (r.parameter) {
    case "lam": return up ? "If past prescribing were remembered longer" : "If past prescribing were forgotten faster";
    case "delay": return r.value === 0 ? "If prescribing affected resistance straight away" : "If prescribing took one more quarter to show";
    case "kappa": return up ? "If resistance built up twice as fast" : "If resistance built up half as fast";
    case "delta": return up ? "If resistance faded faster" : "If resistance faded more slowly";
    case "rho": return r.value === 0 ? "If the drugs did not share resistance" : "If the drugs shared resistance strongly";
    case "resistance_noise": return r.value === 0 ? "Without random swings in resistance" : "With random swings in resistance";
    default: return `If ${r.short}`;
  }
}

/* The outcome in everyday words: direction and size when the interval excludes zero, otherwise no clear change. */
function outcome(diff) {
  if (diff.mean === 0 && diff.lo === 0 && diff.hi === 0) return { text: "nothing would change", tone: "neutral" };
  const size = Math.abs(diff.mean * 100);
  const amount = size < 0.1 ? size.toFixed(2) : size.toFixed(1);
  if (diff.lo > 0) return { text: `failure would rise by ${amount} points: clearly worse`, tone: "worse" };
  if (diff.hi < 0) return { text: `failure would drop by ${amount} points: clearly better`, tone: "better" };
  return { text: "no clear change: these seeds cannot tell the difference", tone: "neutral" };
}

/* One spoken summary per policy: the biggest clear lever, and the settings that make no clear difference. */
function spokenSummary(label, rows) {
  const clear = rows.filter((r) => r.available && (r.diff.lo > 0 || r.diff.hi < 0))
    .sort((a, b) => Math.abs(b.diff.mean) - Math.abs(a.diff.mean));
  const unclear = rows.filter((r) => r.available && !(r.diff.lo > 0 || r.diff.hi < 0));
  const parts = [];
  if (clear.length) {
    const top = clear[0];
    parts.push(`For ${label}, the biggest lever: ${whatIf(top).toLowerCase()}, ${outcome(top.diff).text.split(":")[0]}.`);
    const helps = clear.filter((r) => r.diff.mean < 0 && r !== top).map((r) => whatIf(r).replace(/^If /, "").replace(/^Without /, "without "));
    if (helps.length) parts.push(`It would also improve ${helps.length === 1 ? "if" : "if, for example,"} ${helps[0].charAt(0).toLowerCase() + helps[0].slice(1)}.`);
  } else {
    parts.push(`For ${label}, none of the changes makes a clear difference on these seeds.`);
  }
  if (unclear.length) {
    const names = { lam: "the memory of past prescribing", delay: "the delay", kappa: "how fast resistance builds", delta: "how fast resistance fades",
      rho: "shared resistance", resistance_noise: "random swings" };
    const list = [...new Set(unclear.map((r) => names[r.parameter] || r.label))];
    parts.push(`No clear effect from ${list.join(", ")}.`);
  }
  return parts.join(" ");
}

/* ================================================================== Simulator */

const Sim = {
  options: null,
  state: null,
  run: null,
  playTimer: null,

  async show() {
    if (!this.options) {
      try {
        this.options = await getJSON("/api/simulator/options");
        this.initState();
        const shared = this.readLink();
        this.renderControls();
        if (shared && shared.get("run") === "1") this.start();
      } catch (error) {
        showMessage("sim-message", `Could not load the simulator options: ${error.message}`, true);
        return;
      }
    }
    if (this.run) this.renderAll();
  },

  /* A run's settings travel in the hash (#sim?env=…&policies=…&run=1), so a link reproduces the same paired run. */
  readLink() {
    const query = location.hash.split("?")[1];
    if (!query) return null;
    const q = new URLSearchParams(query);
    const s = this.state;
    if (this.options.environments.some((e) => e.key === q.get("env"))) s.env = q.get("env");
    for (const [name, value] of q.entries()) {
      if (name.startsWith("p.") && name.slice(2) in s.params && Number.isFinite(Number(value))) s.params[name.slice(2)] = Number(value);
    }
    if (q.has("classes")) s.classSizes = q.get("classes").split(/[\s,]+/).join(" ");
    if (q.has("policies")) s.selected = new Set(q.get("policies").split(",").filter(Boolean));
    for (const [name, field] of [["seeds", "seeds"], ["first", "firstSeed"], ["period", "period"]]) {
      if (q.has(name) && Number.isFinite(Number(q.get(name)))) s[field] = Number(q.get(name));
    }
    if (q.has("ref")) s.reference = q.get("ref");
    return q;
  },

  writeLink(body) {
    const q = new URLSearchParams({ env: body.env, policies: body.policies.join(","), seeds: body.seeds, first: body.first_seed,
      ref: body.reference, period: body.cycling_period });
    for (const [name, value] of Object.entries(body.params)) {
      if (name === "class_sizes") q.set("classes", value.join(" "));
      else q.set(`p.${name}`, value);
    }
    q.set("run", "1");
    history.replaceState(null, "", `#sim?${q.toString()}`);
  },

  initState() {
    const o = this.options;
    const params = {};
    for (const p of o.params) params[p.name] = p.default;
    for (const env of o.environments) for (const p of env.params) params[p.name] = p.default;
    const panel = o.environments.find((e) => e.key === "class_panel");
    this.state = {
      env: "two_drug",
      params,
      classSizes: panel ? panel.class_sizes.default.join(" ") : "",
      selected: new Set(["fixed", "cycling", "tuned-rotation", "uniform", "greedy", "planner"]),
      seeds: o.seeds.default,
      firstSeed: o.seeds.first,
      period: o.cycling_period.default,
      reference: "planner",
    };
  },

  canonicalOrder() {
    return [...this.options.policies.map((p) => p.key), ...this.options.learned.map((l) => l.key)];
  },

  applicable(key) {
    const env = this.state.env;
    if (this.options.learned.some((l) => l.key === key)) return env === "class_panel";
    if (key === "within-class" || key === "cross-class") return env !== "two_drug";
    return true;
  },

  renderControls() {
    const o = this.options;
    const s = this.state;
    const root = byId("sim-controls");
    clear(root);

    const envSelect = el("select", { id: "env-select", onchange: (e) => { s.env = e.target.value; this.renderControls(); } },
      o.environments.map((env) => el("option", { value: env.key, selected: env.key === s.env }, env.label)));
    const env = o.environments.find((e) => e.key === s.env);
    root.append(el("h3", { text: "Environment" }), el("div", { class: "field" }, envSelect), el("p", { class: "sub", text: env.description }));

    const envParams = el("div", { class: "env-params" });
    if (env.key === "class_panel") {
      const spec = env.class_sizes;
      envParams.append(el("div", { class: "field" },
        el("label", { class: "field-label", for: "class-sizes" }, el("span", { text: "Class sizes" }),
          el("span", { class: "hint", text: `up to ${spec.max_classes} classes, ${spec.max_drugs} drugs` })),
        el("input", { id: "class-sizes", type: "text", value: s.classSizes, inputmode: "numeric",
          oninput: (e) => { s.classSizes = e.target.value; } })));
    }
    for (const p of env.params) envParams.append(this.slider(p));
    root.append(el("div", { style: "margin-top:10px" }, envParams));

    root.append(el("h3", { text: "Dynamics" }));
    for (const p of o.params) root.append(this.slider(p));

    root.append(el("h3", { text: "Policies" }));
    const boxes = el("div", { id: "policy-boxes" });
    for (const p of o.policies) {
      const ok = this.applicable(p.key);
      const extra = p.key === "cycling"
        ? el("span", { class: "inline", style: "margin-top:4px" }, "period",
          el("input", { type: "number", min: o.cycling_period.min, max: o.cycling_period.max, step: 1, value: s.period,
            "aria-label": "Cycling period in quarters", onchange: (e) => { s.period = Number(e.target.value); } }), "q")
        : null;
      boxes.append(this.checkbox(p.key, p.label, ok ? p.note : "not offered on this environment (as in ocmdp.eval.vv.comparators)", ok, extra));
    }
    root.append(boxes);

    root.append(el("h3", { text: "Learned agents" }));
    const learnedBox = el("div", { id: "learned-boxes" });
    if (!o.learned.length) learnedBox.append(el("p", { class: "sub", text: "None available." }));
    for (const l of o.learned) {
      const ok = this.applicable(l.key);
      const note = ok
        ? `${l.checkpoints} checkpoints, ${l.report}; trained ${l.total_quarters} decisions at σ ${l.sigma}`
        : "runs on the class panel only";
      learnedBox.append(this.checkbox(l.key, l.label, note, ok));
    }
    root.append(learnedBox);
    if (o.learned_notes.length) {
      root.append(el("details", {}, el("summary", { text: "Why other agents are not offered" }),
        el("ul", { class: "notes" }, o.learned_notes.map((n) => el("li", { text: n })))));
    }

    root.append(el("h3", { text: "Seeds" }));
    root.append(el("div", { class: "two-col" },
      el("label", { class: "field" }, el("span", { class: "field-label" }, "Seeds"),
        el("input", { type: "number", min: o.seeds.min, max: o.seeds.max, step: 1, value: s.seeds, onchange: (e) => { s.seeds = Number(e.target.value); } })),
      el("label", { class: "field" }, el("span", { class: "field-label" }, "First seed"),
        el("input", { type: "number", min: o.seeds.first, max: o.seeds.last, step: 1, value: s.firstSeed, onchange: (e) => { s.firstSeed = Number(e.target.value); } }))));
    root.append(el("p", { class: "sub", text: `${o.seeds.tier} tier, ${o.seeds.first}–${o.seeds.last}; ${o.seeds.episode_seed}.` }));

    root.append(el("h3", { text: "Reference" }));
    root.append(el("div", { class: "field" }, el("select", { id: "reference-select", "aria-label": "Reference policy for paired differences",
      onchange: (e) => { s.reference = e.target.value; } })));
    root.append(el("p", { class: "sub", text: "Paired differences are each policy minus this one, seed by seed." }));

    root.append(el("div", { class: "run-row" },
      el("button", { type: "button", class: "button", id: "run-button", onclick: () => this.start() }, "Run")));
    root.append(el("p", { class: "sub", style: "margin-top:8px",
      text: `At most ${o.limits.max_policies} policies per run; requests estimated over about ${o.limits.time_budget_s} s are refused before they start.` }));
    this.syncSelection();
  },

  slider(p) {
    const s = this.state;
    const id = `param-${p.name}`;
    const number = el("input", { type: "number", min: p.min, max: p.max, step: p.step, value: s.params[p.name], "aria-label": p.label });
    const range = el("input", { type: "range", id, min: p.min, max: p.max, step: p.step, value: s.params[p.name] });
    range.addEventListener("input", () => { number.value = range.value; s.params[p.name] = Number(range.value); });
    number.addEventListener("change", () => {
      const v = Math.min(p.max, Math.max(p.min, Number(number.value)));
      number.value = v;
      range.value = v;
      s.params[p.name] = v;
    });
    return el("div", { class: "field" },
      el("label", { class: "field-label", for: id }, el("span", { text: p.label }), el("span", { class: "hint", text: p.help })),
      el("div", { class: "slider-row" }, range, number));
  },

  checkbox(key, label, note, enabled, extra = null) {
    const input = el("input", { type: "checkbox", value: key, checked: this.state.selected.has(key) && enabled, disabled: !enabled,
      onchange: (e) => {
        if (e.target.checked) this.state.selected.add(key);
        else this.state.selected.delete(key);
        this.syncSelection();
      } });
    return el("label", { class: `check${enabled ? "" : " disabled"}` }, input,
      el("span", {}, label, el("span", { class: "note", text: note }), extra));
  },

  chosen() {
    return this.canonicalOrder().filter((k) => this.state.selected.has(k) && this.applicable(k));
  },

  syncSelection() {
    const chosen = this.chosen();
    const max = this.options.limits.max_policies;
    for (const input of document.querySelectorAll("#policy-boxes input[type=checkbox], #learned-boxes input[type=checkbox]")) {
      const ok = this.applicable(input.value);
      input.disabled = !ok || (!input.checked && chosen.length >= max);
    }
    const select = byId("reference-select");
    if (!select) return;
    clear(select);
    const labels = Object.fromEntries([...this.options.policies.map((p) => [p.key, p.label]), ...this.options.learned.map((l) => [l.key, l.label])]);
    if (!chosen.includes(this.state.reference)) this.state.reference = chosen.includes("planner") ? "planner" : chosen[0];
    for (const key of chosen) select.append(el("option", { value: key, selected: key === this.state.reference }, labels[key]));
  },

  request() {
    const s = this.state;
    const env = this.options.environments.find((e) => e.key === s.env);
    const params = {};
    for (const p of [...this.options.params, ...env.params]) params[p.name] = s.params[p.name];
    if (s.env === "class_panel") params.class_sizes = s.classSizes.trim().split(/[\s,]+/).filter(Boolean).map(Number);
    return { env: s.env, params, policies: this.chosen(), seeds: s.seeds, first_seed: s.firstSeed, reference: s.reference, cycling_period: s.period };
  },

  async start() {
    const body = this.request();
    if (!body.policies.length) {
      showMessage("sim-message", "Choose at least one policy.", true);
      return;
    }
    this.stopPlayback();
    showMessage("sim-message", "");
    this.writeLink(body);
    const button = byId("run-button");
    button.disabled = true;
    button.textContent = "Running…";
    try {
      const response = await fetch("/api/simulate/stream", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || `${response.status} ${response.statusText}`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const chunk = buffer.slice(0, cut);
          buffer = buffer.slice(cut + 2);
          const event = /^event: (.*)$/m.exec(chunk);
          const data = /^data: (.*)$/m.exec(chunk);
          if (event && data) this.handle(event[1], JSON.parse(data[1]));
        }
      }
      if (this.run && !this.run.done) showMessage("sim-message", "The run ended before every policy finished.", true);
    } catch (error) {
      showMessage("sim-message", error.message, true);
    } finally {
      button.disabled = false;
      button.textContent = "Run";
    }
  },

  handle(event, payload) {
    if (event === "plan") {
      const order = this.canonicalOrder();
      const keys = payload.policies.map((p) => p.key);
      const colors = {};
      [...keys].sort((a, b) => order.indexOf(a) - order.indexOf(b)).forEach((key, i) => { colors[key] = PALETTE[i % PALETTE.length]; });
      this.run = { plan: payload, results: {}, status: Object.fromEntries(keys.map((k) => [k, "queued"])), colors, done: false,
        focus: keys[0], whyFocus: keys[0], interpFocus: null, quarter: payload.params.horizon_quarters, summary: null, cf: {}, interp: {}, interpNote: null,
        workerOrder: [...payload.policies.map((p) => ({ key: p.key, label: p.label })), { key: "counterfactual", label: "Counterfactuals" }, { key: "interpretability", label: "Interpretability" }],
        workers: Object.fromEntries([...keys, "counterfactual", "interpretability"].map((k) => [k, { status: "queued" }])) };
      if (this.workerTimer) clearInterval(this.workerTimer);
      this.workerTimer = setInterval(() => this.renderWorkers(), 500);
      byId("summary-strip").hidden = true;
      byId("sim-empty").hidden = true;
      byId("sim-results").hidden = true;
      byId("playback").hidden = true;
      const notes = byId("run-notes");
      clear(notes);
      for (const note of payload.notes) notes.append(el("li", { text: note }));
      byId("run-notes-panel").hidden = !payload.notes.length;
      this.renderCards();
    } else if (event === "running") {
      this.run.status[payload.key] = "running";
      this.run.workers[payload.key] = { status: "running", started: performance.now() };
      this.renderCards();
      this.renderWorkers();
    } else if (event === "result") {
      this.run.results[payload.key] = payload;
      this.run.status[payload.key] = "done";
      this.run.workers[payload.key] = { status: "done", seconds: payload.seconds };
      byId("sim-results").hidden = false;
      this.renderAll();
    } else if (event === "summary") {
      this.run.summary = payload;
      this.renderSummaryStrip();
      this.renderPairs();
      this.renderSummary();
      this.renderFailure();
    } else if (event === "worker") {
      const w = this.run.workers[payload.key] || {};
      this.run.workers[payload.key] = { ...w, ...payload, started: payload.status === "running" ? performance.now() : w.started };
      this.renderWorkers();
      if (payload.key === "counterfactual" && payload.status !== "running") this.renderWhy();
    } else if (event === "counterfactual") {
      this.run.cf[payload.key] = payload;
      this.renderWhy();
    } else if (event === "interpretability") {
      if (payload.key == null) this.run.interpNote = payload.note;
      else {
        this.run.interp[payload.key] = payload;
        if (!this.run.interpFocus) this.run.interpFocus = payload.key;
      }
      this.renderInterp();
    } else if (event === "done") {
      if (this.workerTimer) clearInterval(this.workerTimer);
      this.workerTimer = null;
      this.run.done = true;
      this.run.seconds = payload.seconds;
      const scrubber = byId("scrubber");
      scrubber.max = this.run.plan.params.horizon_quarters;
      scrubber.value = scrubber.max;
      byId("quarter-label").textContent = `Quarter ${scrubber.max} of ${scrubber.max}`;
      byId("playback").hidden = false;
      this.renderAll();
    } else if (event === "error") {
      showMessage("sim-message", payload.error, true);
    }
  },

  label(key) {
    return this.run.plan.policies.find((p) => p.key === key).label;
  },

  doneKeys() {
    return this.run.plan.policies.map((p) => p.key).filter((k) => this.run.results[k]);
  },

  renderAll() {
    if (!this.run) return;
    this.renderCards();
    if (!this.doneKeys().length) return;
    this.renderFailure();
    this.renderFocus();
    this.renderSummary();
    this.renderWorkers();
    this.renderSummaryStrip();
    this.renderPairs();
    this.renderWhy();
    this.renderInterp();
  },

  renderWorkers() {
    const run = this.run;
    if (!run) return;
    const root = byId("workers");
    root.hidden = false;
    clear(root);
    root.append(el("span", { class: "workers-label", text: "Workers" }));
    for (const w of run.workerOrder) {
      const state = run.workers[w.key] || { status: "queued" };
      const status = state.status;
      const time = status === "done" && Number.isFinite(state.seconds) ? `${state.seconds.toFixed(1)} s`
        : status === "running" && state.started ? `${((performance.now() - state.started) / 1000).toFixed(1)} s` : status;
      root.append(el("span", { class: `worker ${status}`, title: `${w.label}: ${status}` },
        el("span", { class: "dot" }), el("span", { text: w.label }), el("span", { class: "t", text: time })));
    }
  },

  renderSummaryStrip() {
    const run = this.run;
    const strip = byId("summary-strip");
    if (!run || !run.summary || !run.summary.ranking.length) { strip.hidden = true; return; }
    const best = run.summary.ranking[0];
    const leaders = best.filter((r) => r.rank === 1);
    const separated = run.summary.pairs.filter((p) => p.separated).length;
    clear(strip);
    const item = (k, v) => el("div", { class: "item" }, el("span", { class: "k", text: k }), el("span", { class: "v", text: v }));
    strip.append(
      item(leaders.length > 1 ? "Lowest failure (tied)" : "Lowest failure", `${leaders.map((r) => r.label).join(", ")} · ${(leaders[0].mean * 100).toFixed(2)}%`),
      item("Paired seeds", String(run.summary.n)),
      item("Reference", this.label(run.plan.reference)),
      item("Pairs separated", `${separated} of ${run.summary.pairs.length}`));
    strip.hidden = false;
  },

  renderPairs() {
    const run = this.run;
    if (!run || !run.summary) return;
    const s = run.summary;
    byId("pairs-sentence").textContent = s.sentence;
    byId("pairs-title").textContent = s.findings && s.findings.summary ? s.findings.summary : "Baseline comparisons";
    const ranking = byId("ranking");
    clear(ranking);
    s.ranking.forEach((group) => {
      ranking.append(el("div", { class: "rank-group" },
        group.map((r, i) => el("span", { class: "rank-item" },
          i === 0 || group[i - 1].rank !== r.rank ? el("span", { class: "rank-no", text: `#${r.rank}` }) : null,
          el("span", { class: "key-rect", style: `background:${run.colors[r.key]};margin:0 4px -1px 2px` }),
          `${r.label} ${(r.mean * 100).toFixed(2)}%`, r.tied ? el("span", { class: "tie", text: " (tied)" }) : null))));
    });
    const columns = [{ key: "pair", label: "Pair (A − B)" }, { key: "d", label: "A − B, points", num: true }, { key: "ci", label: "95% interval, points", num: true },
      { key: "sep", label: "Separated?" }, { key: "why", label: "Reading" }];
    // the API gives both orientations of every pair; show each pair once, in the run's policy order
    const order = run.plan.policies.map((p) => p.key);
    const rows = s.pairs.filter((p) => order.indexOf(p.a) < order.indexOf(p.b)).map((p) => ({
      pair: el("span", {}, swatch(run.colors[p.a], p.a_label, "rect"), " − ", swatch(run.colors[p.b], p.b_label, "rect")),
      d: deltaChip(p.mean, p.lo, p.hi),
      ci: `[${points(p.lo)}, ${points(p.hi)}]`,
      sep: el("span", { class: p.separated ? "sep-yes" : "sep-no", text: p.separated ? "yes" : "no" }),
      why: el("span", { class: "why", text: p.sentence }),
    }));
    const holder = byId("pairs-table");
    clear(holder);
    holder.append(table(columns, rows));
  },

  renderWhy() {
    const run = this.run;
    if (!run) return;
    const keys = this.doneKeys();
    if (!keys.length) return;
    if (!keys.includes(run.whyFocus)) run.whyFocus = keys[0];
    const select = byId("why-policy");
    clear(select);
    for (const key of keys) select.append(el("option", { value: key, selected: key === run.whyFocus }, this.label(key)));
    select.onchange = (e) => { run.whyFocus = e.target.value; this.renderWhy(); };
    const result = run.results[run.whyFocus];
    byId("why-sentence").textContent = result.sentence || "";
    const a = result.attribution;
    byId("attr-title").textContent = a && a.finding ? a.finding : "What carries the failure";
    byId("attr-sentence").textContent = a ? a.sentence : "not measured";
    if (a) {
      const rows = a.contributions.map((c) => ({ label: `Mechanism ${c.mechanism + 1}`, value: c.mean * 100, lo: c.lo * 100, hi: c.hi * 100, color: RAMP[3],
        tip: { title: `Mechanism ${c.mechanism + 1}, quarter ${a.quarter}`, rows: [{ value: `${(c.mean * 100).toFixed(2)} points [${(c.lo * 100).toFixed(2)}, ${(c.hi * 100).toFixed(2)}]`, label: "failure drop if reset, 95% CI" }],
          notes: `over ${c.n} seeds; exact, from ocmdp.core.selection.failure_probability` } }))
        .sort((x, y) => y.value - x.value);
      barChart(byId("chart-attribution"), { rows, xTitle: "Drop in final-quarter failure if the mechanism were reset (points)", format: (v) => v.toFixed(2),
        ariaLabel: "Failure carried by each mechanism" });
    }
    const d = result.diversity;
    const boxes = byId("diversity-boxes");
    clear(boxes);
    if (d) {
      const stat = (label, x, max) => el("div", { class: "stat" }, el("div", { class: "stat-label", text: label }),
        el("div", { class: "stat-value", text: `${fmt(x.mean, 2)} nats` }),
        el("div", { class: "stat-ci", text: `95% ${fmtInterval(x.lo, x.hi, 2)}${max != null ? ` · max ${fmt(max, 2)}` : ""}` }));
      boxes.append(stat("Entropy over drugs given", d.drug, d.drug_max), stat("Entropy over classes given", d.class, d.class_max),
        stat("Occupancy entropy, drugs", d.occupancy, d.drug_max), stat("Occupancy entropy, classes", d.occupancy_class, d.class_max));
    }
    byId("diversity-sentence").textContent = d ? d.sentence : "not measured";
    divergingKey(byId("cf-key"));
    const cf = run.cf[run.whyFocus];
    const holder = byId("cf-table");
    clear(holder);
    const cfWorker = run.workers.counterfactual || {};
    if (!cf) {
      byId("cf-title").textContent = "What would change it";
      holder.append(el("p", { class: "muted", text: cfWorker.status === "done" ? "No counterfactuals for this policy in this run." : "Counterfactuals are running…" }));
      return;
    }
    byId("cf-title").textContent = cf.finding || "What would change it";
    if (cf.skipped) {
      holder.append(el("p", { class: "muted", text: `Skipped: the estimated ${fmt(cf.estimate_s, 1)} s exceeds the panel's time cap for this policy.` }));
      return;
    }
    holder.append(el("p", { class: "explain good spoken", text: spokenSummary(cf.label, cf.rows) }));
    const columns = [{ key: "change", label: "What if…" }, { key: "say", label: "In plain words" }, { key: "d", label: "Change, points", num: true },
      { key: "efr", label: "Expected failure", num: true }];
    const rows = cf.rows.map((r) => {
      const o = r.available ? outcome(r.diff) : null;
      return {
        change: el("span", {}, el("strong", { text: whatIf(r) }), el("span", { class: "why", text: r.short })),
        say: r.available
          ? el("span", {}, el("span", { class: `say ${o.tone}`, text: `${o.text.charAt(0).toUpperCase()}${o.text.slice(1)}.` }),
            el("details", { class: "detail" }, el("summary", { text: "details" }), el("span", { class: "why", text: r.sentence })))
          : el("span", { class: "why", text: r.sentence }),
        d: r.available ? el("span", {}, deltaChip(r.diff.mean, r.diff.lo, r.diff.hi), el("span", { class: "ci", text: `[${points(r.diff.lo)}, ${points(r.diff.hi)}]` })) : "—",
        efr: r.available ? valueCell(r.expected_failure_rate.mean, r.expected_failure_rate.lo, r.expected_failure_rate.hi) : "not measured",
      };
    });
    holder.append(table(columns, rows));
    holder.append(el("p", { class: "provenance-line", text: `Now: ${fmt(cf.base.mean)} ${fmtInterval(cf.base.lo, cf.base.hi)} over ${cf.base.n} seeds; each row re-runs this policy on the same seeds with one setting changed (${fmt(cf.seconds, 1)} s).` }));
  },

  renderInterp() {
    const run = this.run;
    if (!run) return;
    const body = byId("interp-body");
    const keys = Object.keys(run.interp);
    const wrap = byId("interp-select-wrap");
    clear(body);
    if (!keys.length) {
      wrap.hidden = true;
      const w = run.workers.interpretability || {};
      body.append(el("p", { class: "muted", text: run.interpNote || (w.status === "running" ? "Interpreting the learned agents…" : "Interpretability runs after the counterfactuals.") }));
      return;
    }
    wrap.hidden = false;
    if (!keys.includes(run.interpFocus)) run.interpFocus = keys[0];
    const select = byId("interp-policy");
    clear(select);
    for (const key of keys) select.append(el("option", { value: key, selected: key === run.interpFocus }, run.interp[key].label));
    select.onchange = (e) => { run.interpFocus = e.target.value; this.renderInterp(); };
    const it = run.interp[run.interpFocus];
    byId("interp-title").textContent = it.sensitivity && it.sensitivity.finding ? it.sensitivity.finding : "Inside the learned agent";
    const left = el("div", {}, el("h4", { text: "Which inputs move the policy" }), el("div", { class: "chart" }), el("p", { class: "explain small", text: it.sensitivity.sentence }));
    const right = el("div", {}, el("h4", { text: it.over_time.finding || "Class masses over time" }), el("div", { class: "chart" }), el("div", { class: "chart" }),
      el("p", { class: "explain small", text: it.over_time.sentence }));
    body.append(el("div", { class: "two-up" }, left, right));
    const blocks = it.sensitivity.blocks.map((b, i) => ({ label: `${b.label} (${b.size} inputs)`, value: b.mean_abs_gradient, color: RAMP[5 - Math.min(5, i)],
      tip: { title: b.label, rows: [{ value: fmt(b.mean_abs_gradient, 4), label: "mean |∂π/∂o| per input" }], notes: `over ${it.sensitivity.states} sampled states` } }))
      .sort((x, y) => y.value - x.value);
    barChart(left.querySelector(".chart"), { rows: blocks, xTitle: "mean |∂π/∂o| per input", format: (v) => fmt(v, 3), ariaLabel: "Policy sensitivity by observation block" });
    const ot = it.over_time;
    const classes = run.plan.classes;
    const layers = classes.map((c, k) => ({ label: c.label, short: `Class ${k + 1}`, color: PALETTE[k % PALETTE.length], values: ot.class_mass_mean.map((row) => row[k]) }));
    const charts = right.querySelectorAll(".chart");
    stackedArea(charts[0], { x: ot.quarters, layers, height: 200, xTitle: "Quarter", yTitle: "Policy mass", ariaLabel: "Policy class masses per quarter",
      tooltip: (i) => ({ title: `Quarter ${ot.quarters[i]}`, rows: layers.map((l) => ({ color: l.color, kind: "rect", value: fmt(l.values[i], 3), label: l.label })) }) });
    lineChart(charts[1], { series: [{ key: "h", label: "Class entropy", color: RAMP[3],
      points: ot.quarters.map((q, i) => ({ x: q, y: ot.class_entropy[i], lo: ot.class_entropy_lo[i], hi: ot.class_entropy_hi[i] })) }],
      bands: true, height: 170, yMin: 0, yMax: ot.class_max, xTitle: "Quarter", yTitle: "Class entropy (nats)", valueFormat: (v) => fmt(v, 3),
      tooltipTitle: (x) => `Quarter ${x} · mean [95% CI]`, ariaLabel: "Policy class entropy per quarter" });
    const local = it.local;
    if (local) {
      body.append(el("h4", { class: "section-gap", text: local.finding || "Local counterfactual on the state" }));
      const columns = [{ key: "m", label: "Raise resistance of" }, { key: "top", label: "Top class now" }, { key: "before", label: "Its probability now", num: true },
        { key: "after", label: "After +" + local.bump, num: true }, { key: "d", label: "Change, points", num: true }, { key: "flip", label: "Top class changes", num: true }];
      body.append(el("div", { class: "table-wrap" }, table(columns, local.rows.map((r) => ({
        m: `Mechanism ${r.mechanism + 1}`, top: r.top_class_before, before: fmt(r.top_probability_before, 3), after: fmt(r.top_probability_after, 3),
        d: el("span", { class: "delta neutral", text: `${points(r.change.mean)} [${points(r.change.lo)}, ${points(r.change.hi)}]` }),
        flip: `${r.top_class_changes} of ${r.n} seeds` })))));
      body.append(el("p", { class: "explain small", text: local.sentence }));
    }
  },

  renderCards() {
    const run = this.run;
    const root = byId("agent-cards");
    clear(root);
    const Q = run.plan.params.horizon_quarters;
    for (const policy of run.plan.policies) {
      const key = policy.key;
      const status = run.status[key];
      const result = run.results[key];
      const body = [];
      if (result) {
        const e = result.expected_failure_rate;
        body.push(el("div", { class: "big", text: `${fmt(e.mean)} ± ${fmt(e.half_width)}` }));
        body.push(el("div", { class: "meta", text: `95% CI ${fmtInterval(e.lo, e.hi)}` }));
        body.push(el("div", { class: "meta", text: `IQM ${fmt(e.iqm)} · n = ${e.n} seeds · ${result.seconds.toFixed(1)} s` }));
        body.push(el("div", { class: "meta", text: result.paired
          ? `vs ${this.label(result.paired.reference)}: ${fmtSigned(result.paired.mean)} ${fmtInterval(result.paired.lo, result.paired.hi)}`
          : "reference for paired differences" }));
        if (result.sentence) body.push(el("div", { class: "card-why", text: result.sentence }));
        if (run.done && run.quarter < Q && run.quarter >= 1) {
          const b = result.bands.failure;
          const i = run.quarter - 1;
          body.push(el("div", { class: "meta", text: `quarter ${run.quarter}: ${fmt(b.mean[i])} ${fmtInterval(b.lo[i], b.hi[i])}` }));
        }
      } else {
        body.push(el("div", { class: "meta", text: status === "running" ? "running on every seed…" : "waiting" }));
      }
      const card = el("button", { type: "button", class: "agent-card", "aria-pressed": run.focus === key ? "true" : "false",
        onclick: () => { run.focus = key; this.renderAll(); } },
        el("div", { class: "card-top" },
          el("span", { class: "name", title: policy.label }, el("span", { class: "key-line", style: `background:${run.colors[key]}` }), el("span", { text: policy.label })),
          el("span", { class: `chip ${status}`, text: status })),
        body);
      root.append(card);
    }
  },

  renderFailure() {
    const run = this.run;
    const keys = this.doneKeys();
    const series = keys.map((key) => {
      const b = run.results[key].bands.failure;
      return { key, label: this.label(key), color: run.colors[key],
        points: b.mean.map((m, i) => ({ x: i + 1, y: m, lo: b.lo[i], hi: b.hi[i] })) };
    });
    legend(byId("legend-failure"), series);
    byId("failure-title").textContent = run.summary && run.summary.findings && run.summary.findings.failure ? run.summary.findings.failure : "Expected failure per quarter";
    const Q = run.plan.params.horizon_quarters;
    lineChart(byId("chart-failure"), {
      series, bands: true, directLabels: true, height: 300, xDomain: [1, Q], yMin: 0, yMax: 1, upto: run.done ? run.quarter : null,
      cursor: run.done && run.quarter < Q ? run.quarter : null, xTitle: "Quarter", yTitle: "Expected failure",
      tooltipTitle: (x) => `Quarter ${x} · mean [95% CI] over ${run.plan.seeds.length} seeds`, ariaLabel: "Expected failure per quarter by policy",
    });
    const columns = [{ key: "q", label: "Quarter", num: true }, ...series.map((s) => ({ key: s.key, label: s.label, num: true }))];
    const rows = [];
    for (let i = 0; i < Q; i += 1) {
      const row = { q: i + 1 };
      for (const s of series) row[s.key] = valueCell(s.points[i].y, s.points[i].lo, s.points[i].hi);
      rows.push(row);
    }
    const holder = byId("table-failure");
    clear(holder);
    holder.append(table(columns, rows));
  },

  renderFocus() {
    const run = this.run;
    const select = byId("focus-policy");
    const keys = this.doneKeys();
    if (!keys.includes(run.focus)) run.focus = keys[0];
    clear(select);
    for (const key of keys) select.append(el("option", { value: key, selected: key === run.focus }, this.label(key)));
    select.onchange = (e) => { run.focus = e.target.value; this.renderAll(); };
    const result = run.results[run.focus];
    const plan = run.plan;
    const Q = plan.params.horizon_quarters;
    const M = plan.n_mechanisms;
    const xs = Array.from({ length: Q + 1 }, (_, i) => i);
    const upto = run.done ? run.quarter : null;
    const cursor = run.done && run.quarter < Q ? run.quarter : null;
    byId("resistance-title").textContent = result.findings && result.findings.resistance ? result.findings.resistance : "Resistance per mechanism";
    byId("occupancy-title").textContent = result.findings && result.findings.occupancy ? result.findings.occupancy : "Occupancy by drug class";
    const r = result.bands.resistance;
    const mech = Array.from({ length: M }, (_, m) => ({
      key: `m${m}`, label: `Mechanism ${m + 1}`, color: PALETTE[m % PALETTE.length],
      points: xs.map((q) => ({ x: q, y: r.mean[q][m], lo: r.lo[q][m], hi: r.hi[q][m] })),
    }));
    legend(byId("legend-resistance"), mech);
    lineChart(byId("chart-resistance"), {
      series: mech, bands: true, directLabels: M <= 4, height: 260, xDomain: [0, Q], yMin: 0, yMax: 1, upto, cursor, xTitle: "Quarter",
      yTitle: "Resistance frequency", tooltipTitle: (x) => (x === 0 ? "Start of the episode" : `After quarter ${x}`),
      ariaLabel: `Resistance per mechanism under ${this.label(run.focus)}`,
    });
    const classes = plan.classes;
    const layers = classes.map((c, k) => ({ label: c.label, short: `Class ${k + 1}`, color: PALETTE[k % PALETTE.length],
      values: result.occupancy_by_class_mean.map((row) => row[k]) }));
    legend(byId("legend-occupancy"), layers, "rect");
    stackedArea(byId("chart-occupancy"), {
      x: xs, layers, upto, cursor, height: 260, xTitle: "Quarter", yTitle: "Occupancy share",
      ariaLabel: `Occupancy by drug class under ${this.label(run.focus)}`,
      tooltip: (i) => ({
        title: i === 0 ? "Start: occupancy before any prescribing" : `After quarter ${i}: occupancy, and the drug mix given in quarter ${i}`,
        rows: layers.map((layer, k) => ({ color: layer.color, kind: "rect",
          value: `${fmt(result.occupancy_by_class_mean[i][k], 3)}${i > 0 ? ` · mix ${fmt(result.mix_by_class_mean[i - 1][k], 3)}` : ""}`,
          label: layer.label })),
      }),
    });
    const columns = [{ key: "q", label: "Quarter", num: true }, { key: "f", label: "Expected failure in quarter", num: true },
      ...mech.map((m) => ({ key: m.key, label: `${m.label} resistance`, num: true })),
      ...classes.map((c, k) => ({ key: `c${k}`, label: `${c.label} occupancy`, num: true }))];
    const rows = xs.map((q) => {
      const row = { q, f: q === 0 ? "" : fmt(result.bands.failure.mean[q - 1]) };
      mech.forEach((m) => { row[m.key] = fmt(m.points[q].y); });
      classes.forEach((c, k) => { row[`c${k}`] = fmt(result.occupancy_by_class_mean[q][k]); });
      return row;
    });
    const holder = byId("table-focus");
    clear(holder);
    holder.append(table(columns, rows));
  },

  renderSummary() {
    const run = this.run;
    const keys = this.doneKeys();
    const ref = run.plan.reference;
    byId("summary-sub").textContent = `Mean expected failure rate over ${run.plan.seeds.length} paired seeds (dev ${run.plan.seeds[0]}–${run.plan.seeds[run.plan.seeds.length - 1]}) with its 95% t-interval; paired differences are against ${this.label(ref)}.`;
    const rows = keys.map((key) => {
      const r = run.results[key];
      const e = r.expected_failure_rate;
      const tipRows = [{ color: run.colors[key], kind: "rect", value: `${fmt(e.mean)} ${fmtInterval(e.lo, e.hi)}`, label: "mean [95% CI]" },
        { value: fmt(e.iqm), label: "interquartile mean" }, { value: String(e.n), label: "seeds" }];
      if (r.paired) tipRows.push({ value: `${fmtSigned(r.paired.mean)} ${fmtInterval(r.paired.lo, r.paired.hi)}`, label: `paired vs ${this.label(ref)}` });
      return { key, label: this.label(key), value: e.mean, lo: e.lo, hi: e.hi, color: run.colors[key],
        tip: { title: this.label(key), rows: tipRows, notes: r.name !== r.label ? `policy ${r.name}` : null } };
    }).sort((a, b) => a.value - b.value);
    byId("summary-sentence").textContent = run.summary ? run.summary.sentence : "";
    byId("summary-title").textContent = run.summary && run.summary.findings && run.summary.findings.summary ? run.summary.findings.summary : "Summary";
    barChart(byId("chart-summary"), { rows, xTitle: "Expected failure rate", ariaLabel: "Mean expected failure rate by policy" });
    const columns = [
      { key: "policy", label: "Policy" }, { key: "mean", label: "Mean", num: true }, { key: "ci", label: "95% CI", num: true },
      { key: "iqm", label: "IQM", num: true }, { key: "n", label: "n", num: true },
      { key: "diff", label: `Paired Δ vs ${this.label(ref)}`, num: true }, { key: "dci", label: "95% CI of Δ", num: true },
      { key: "secs", label: "Runtime (s)", num: true },
    ];
    const tableRows = rows.map((row) => {
      const r = run.results[row.key];
      const e = r.expected_failure_rate;
      return { policy: swatch(run.colors[row.key], row.label, "rect"), mean: fmt(e.mean), ci: fmtInterval(e.lo, e.hi), iqm: fmt(e.iqm), n: e.n,
        diff: r.paired ? fmtSigned(r.paired.mean) : "reference", dci: r.paired ? fmtInterval(r.paired.lo, r.paired.hi) : "",
        secs: r.seconds.toFixed(2) };
    });
    const holder = byId("table-summary");
    clear(holder);
    holder.append(table(columns, tableRows));
  },

  setQuarter(q) {
    this.run.quarter = q;
    byId("scrubber").value = q;
    byId("quarter-label").textContent = `Quarter ${q} of ${this.run.plan.params.horizon_quarters}`;
    this.renderCards();
    this.renderFailure();
    this.renderFocus();
  },

  stopPlayback() {
    if (this.playTimer) clearInterval(this.playTimer);
    this.playTimer = null;
    const play = byId("play");
    play.textContent = "Play";
    play.setAttribute("aria-label", "Play");
  },

  togglePlayback() {
    if (!this.run || !this.run.done) return;
    if (this.playTimer) {
      this.stopPlayback();
      return;
    }
    const Q = this.run.plan.params.horizon_quarters;
    if (this.run.quarter >= Q) this.setQuarter(0);
    const play = byId("play");
    play.textContent = "Pause";
    play.setAttribute("aria-label", "Pause");
    this.playTimer = setInterval(() => {
      if (this.run.quarter >= Q) {
        this.stopPlayback();
        return;
      }
      this.setQuarter(this.run.quarter + 1);
    }, Math.max(60, Math.min(160, 4800 / Q)));
  },
};

/* ================================================================== Board */

const Board = {
  data: null,
  timer: null,
  ticker: null,
  receivedAt: 0,
  previous: {},
  filter: "all",

  show() {
    this.load();
    if (!this.timer) this.timer = setInterval(() => { if (currentTab === "board") this.load(); }, 60000);
    if (!this.ticker) this.ticker = setInterval(() => this.tick(), 1000);
  },

  async load() {
    try {
      const data = await getJSON("/api/board");
      this.previous = this.data ? Object.fromEntries(this.data.agents.map((a) => [a.key, a.state])) : {};
      this.data = data;
      this.receivedAt = Date.now() / 1000;
      showMessage("board-message", "");
      this.render();
    } catch (error) {
      showMessage("board-message", `Could not load the board: ${error.message}`, true);
    }
  },

  render() {
    const data = this.data;
    byId("board-updated").textContent = `Updated ${new Date(data.generated_at * 1000).toLocaleTimeString()}`;
    this.renderAgents();
    const root = byId("board");
    clear(root);
    const names = data.columns.map((c) => c.name);
    root.append(el("div", { class: "board-columns" },
      data.columns.map((c) => el("div", { class: "column-head", title: c.sentence },
        el("span", {}, c.name, el("span", { class: "col-why", text: c.sentence })), el("span", { text: String(c.count) })))));
    for (const epic of data.epics) {
      const empty = !epic.tickets.length;
      const lane = el("section", { class: `lane${empty ? " collapsed" : ""}`, "aria-label": epic.title },
        el("div", { class: "lane-head" }, el("h3", { text: epic.title }),
          el("span", { class: "muted", text: empty ? "no tickets" : `${epic.tickets.length} ticket${epic.tickets.length === 1 ? "" : "s"}` })));
      const grid = el("div", { class: "lane-grid" });
      for (const column of names) {
        const tickets = epic.tickets.filter((t) => t.column === column);
        grid.append(el("div", { class: "lane-cell", "aria-label": `${epic.title}, ${column}` },
          el("span", { class: "cell-name", text: column }),
          tickets.length ? tickets.map((t) => this.ticket(t, data.stages)) : el("span", { class: "cell-empty", text: "—" })));
      }
      lane.append(grid);
      root.append(lane);
    }
    this.renderCluster();
    this.renderTimeline();
  },

  renderAgents() {
    const root = byId("agents");
    clear(root);
    const live = (state) => /running|scored|audited|live|serving/i.test(state) && !/not running/i.test(state);
    for (const a of this.data.agents) {
      const changed = this.previous[a.key] != null && this.previous[a.key] !== a.state;
      const cls = live(a.state) ? "on" : /idle|waiting|unavailable/i.test(a.state) ? "info" : "";
      root.append(el("article", { class: `actor${live(a.state) ? " live" : ""}${changed ? " changed" : ""}` },
        el("div", { class: "actor-top" }, el("span", { class: "actor-role", text: a.role }), el("span", { class: `state ${cls}`, text: a.state })),
        a.does ? el("div", { class: "actor-does", text: a.does }) : null,
        el("div", { class: "actor-work", text: a.work }),
        a.last_change && Number.isFinite(a.last_change.time)
          ? el("div", { class: "actor-when", text: `last change ${when(a.last_change.time)} · ${a.last_change.basis}` }) : null));
    }
  },

  ticket(t, stages) {
    const initial = { owner: "O", cluster: "C", scorer: "S" }[t.assignee] || "?";
    const top = el("div", { class: "ticket-top" }, el("span", { class: "ticket-key", text: t.key }),
      el("span", { class: `assignee ${t.assignee}` }, el("span", { class: "avatar", text: initial }), t.assignee));
    const reached = t.progress ? t.progress.reached : stages.filter((st) => t.stages[st]).length;
    const bar = el("div", { class: "progress", "aria-label": `${reached} of ${stages.length} stages` },
      stages.map((st, i) => el("span", { class: i < reached ? `s${i + 1}` : "", title: `${st}: ${t.stages[st] ? "yes" : "no"}` })));
    const card = t.superseded_by
      ? el("article", { class: "ticket compact", tabindex: 0 }, top, el("div", { class: "slug", text: t.slug }), bar,
        el("div", { class: "pills" }, el("span", { class: "pill superseded", text: `superseded by ${t.superseded_by.replace(/^\d{4}-\d{2}-\d{2}-/, "")}` })))
      : el("article", { class: "ticket", tabindex: 0 }, top,
        el("div", { class: "ticket-title", text: t.title }),
        el("div", { class: "slug", text: t.slug }), bar,
        t.progress ? el("div", { class: "progress-text", text: t.progress.sentence }) : null);
    attachTip(card, () => ({
      title: `${t.key} · ${t.file}`,
      rows: [{ value: t.column, label: "column" }, { value: t.assignee, label: "waiting on" },
        ...stages.map((st) => ({ value: t.stages[st] ? "yes" : "no", label: st }))],
      notes: [
        t.superseded_by ? `superseded by ${t.superseded_by}` : null,
        t.reports.length ? `report present: ${t.reports.map((r) => `${r.path}${r.tier ? ` (${r.tier} tier)` : ""}`).join(", ")}` : null,
        t.score_files.length ? `score files: ${t.score_files.join(", ")}` : null,
      ].filter(Boolean),
    }));
    return card;
  },

  renderCluster() {
    const cluster = this.data.cluster;
    const root = byId("cluster");
    clear(root);
    const fetched = Number.isFinite(cluster.fetched_at) ? new Date(cluster.fetched_at * 1000).toLocaleTimeString() : "never";
    byId("cluster-sub").textContent = `This project's jobs on ${cluster.host || "the cluster"}, names starting test- or launcher-check-. Fetched ${fetched}, cached ${cluster.ttl_s ?? 60} s.`;
    if (!cluster.available) {
      root.append(el("div", { class: "unavailable" }, el("strong", { text: "cluster status unavailable" }), el("span", { class: "muted", text: cluster.detail || cluster.message || "" })));
      return;
    }
    if (!cluster.jobs.length) {
      root.append(el("p", { class: "muted", text: "No project jobs in the queue: the Claim B test arms have finished." }));
      return;
    }
    for (const job of cluster.jobs) {
      const state = job.state.toLowerCase();
      root.append(el("div", { class: "job" },
        el("div", { class: "job-top" }, el("span", { class: "job-name", text: job.name }),
          el("span", { class: `chip ${state === "running" ? "done" : state === "pending" ? "queued" : ""}`, text: job.state })),
        el("div", { class: "job-meta" }, el("span", { text: `job ${job.id} · agent: cluster` }),
          el("span", { class: "timer", "data-elapsed": job.elapsed_s ?? "", "data-state": state, text: job.elapsed }))));
    }
    this.tick();
  },

  tick() {
    if (!this.data || currentTab !== "board") return;
    const since = Date.now() / 1000 - this.receivedAt;
    byId("board-countdown").textContent = `next refresh in ${Math.max(0, Math.round(60 - since))} s`;
    const lag = Number.isFinite(this.data.cluster.fetched_at) ? this.data.generated_at - this.data.cluster.fetched_at : 0;
    for (const node of document.querySelectorAll("#cluster .timer")) {
      const base = Number(node.dataset.elapsed);
      if (node.dataset.elapsed === "" || !Number.isFinite(base) || node.dataset.state !== "running") continue;
      const total = Math.max(0, Math.round(base + lag + since));
      node.textContent = `${Math.floor(total / 3600)}:${String(Math.floor((total % 3600) / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
    }
  },

  renderTimeline() {
    const tl = this.data.timeline;
    byId("activity-sub").textContent = tl.decisions_file ? `Decisions log ${tl.decisions_file} and git commits, newest first.` : "No decisions file.";
    const filters = byId("timeline-filters");
    clear(filters);
    for (const actor of ["all", ...tl.actors]) {
      filters.append(el("button", { type: "button", class: "filter", "aria-pressed": this.filter === actor ? "true" : "false",
        onclick: () => { this.filter = actor; this.renderTimeline(); } }, actor));
    }
    const root = byId("activity");
    clear(root);
    const events = tl.events.filter((e) => this.filter === "all" || e.actors.includes(this.filter));
    if (!events.length) { root.append(el("p", { class: "muted", text: "Nothing for this actor." })); return; }
    root.append(el("ul", { class: "feed" }, events.slice(0, 80).map((e) => el("li", {},
      el("div", { class: "when" }, el("span", { text: e.exact === false ? `${when(e.time)} (time from the line)` : when(e.time) }),
        el("span", { class: `tag${e.kind === "commit" ? " commit" : ""}`, text: e.kind }),
        e.actors.map((a) => el("span", { class: "tag", text: a }))),
      e.sha ? el("span", { class: "sha", text: e.sha }) : null, e.text))));
  },
};

/* ================================================================== Capabilities */

const Caps = {
  data: null,

  async show() {
    if (!this.data) {
      try {
        this.data = await getJSON("/api/capabilities");
      } catch (error) {
        showMessage("caps-message", `Could not load results: ${error.message}`, true);
        return;
      }
    }
    this.render();
  },

  prov(text, item) {
    const p = item.provenance || item;
    const span = el("span", { class: "prov", tabindex: 0, text });
    attachTip(span, () => ({
      title: "Provenance",
      rows: [{ value: p.source, label: "file" }, { value: p.key, label: "key" }],
      notes: p.interval_key ? [`interval: ${p.interval_source} › ${p.interval_key}`, item.method ? `${item.method}` : null].filter(Boolean) : null,
    }));
    return span;
  },

  entry(id) {
    return this.data.entries.find((e) => e.id === id);
  },

  render() {
    this.redraws = [];
    this.renderHeadlines();
    const root = byId("caps-sections");
    clear(root);
    for (const entry of this.data.entries) {
      const panel = el("section", { class: `panel${["claim", "scatter", "equivalence"].includes(entry.chart) ? " wide" : ""}` });
      panel.append(el("header", { class: "panel-head" },
        el("h3", {}, entry.label, el("span", { class: `badge${/audited|scored/.test(entry.provenance) ? " good" : ""}`, text: entry.provenance })),
        entry.finding ? el("p", { class: "finding", text: entry.finding }) : null,
        entry.note ? el("p", { class: "sub", text: entry.note }) : null));
      if (!entry.available) {
        panel.append(el("p", { class: "unavailable", text: entry.message || "not measured" }), el("p", { class: "provenance-line", text: `Source: ${entry.source}` }));
        root.append(panel);
        continue;
      }
      root.append(panel);
      if (entry.chart === "bars" || entry.chart === "dots") this.rowsSection(panel, entry);
      else if (entry.chart === "lines") this.linesSection(panel, entry);
      else if (entry.chart === "claim") this.claimSection(panel, entry);
      else if (entry.chart === "scatter") this.scatterSection(panel, entry);
      else if (entry.chart === "equivalence") this.equivalenceSection(panel, entry);
      if (entry.versus) {
        const source = panel.querySelector(".provenance-line");
        const box = el("div", { class: "versus" }, el("strong", { text: "Versus baseline: " }), entry.versus);
        if (source) panel.insertBefore(box, source); else panel.append(box);
      }
    }
  },

  renderHeadlines() {
    const root = byId("caps-headlines");
    clear(root);
    for (const entry of this.data.entries.filter((e) => e.headline)) {
      if (entry.available && entry.claim === "B") {
        const p = entry.primary;
        root.append(el("div", { class: "tile verdict" },
          el("div", { class: "tile-label", text: "Claim B: d = OC-SAC − SAC, expected failure, noise 0" }),
          el("div", { class: "tile-value" }, this.prov(fmtSigned(p.mean, 4), { source: entry.source, key: p.keys.mean })),
          el("div", { class: "tile-interval", text: `95% interval ${fmtInterval(p.ci95[0], p.ci95[1], 4, fmtSigned)} · verdict ${entry.verdict.text}` }),
          el("div", { class: "tile-foot", text: `n = ${p.n} paired test seeds · ${entry.provenance}` }),
          el("div", { class: "tile-why", text: entry.finding })));
        continue;
      }
      if (!entry.available) {
        root.append(el("div", { class: "tile" }, el("div", { class: "tile-label", text: entry.label }), el("div", { class: "tile-value", text: "not measured" })));
        continue;
      }
      const item = entry.rows ? entry.rows.find((r) => r.name === entry.headline) : entry.fields.find((f) => f.name === entry.headline);
      if (!item) continue;
      const digits = entry.claim === "A" ? 3 : 4;
      const title = entry.rows ? `${item.label} on TwoDrug, expected failure rate` : `${entry.claim ? `Claim ${entry.claim}: ` : ""}${item.label}`;
      const n = entry.n;
      const extra = entry.cells ? `, ${entry.cells.value} cells` : "";
      root.append(el("div", { class: "tile" },
        el("div", { class: "tile-label", text: title }),
        el("div", { class: "tile-value" }, this.prov(fmt(item.value, digits), item)),
        el("div", { class: "tile-interval", text: `${levelText(item.level)} interval ${fmtInterval(item.lo, item.hi, digits)}` }),
        el("div", { class: "tile-foot", text: `n = ${n.value} ${n.unit}${extra} · ${entry.provenance}` }),
        item.sentence ? el("div", { class: "tile-why", text: item.sentence }) : null));
    }
    for (const card of this.data.pending) {
      root.append(el("div", { class: "tile pending" },
        el("div", { class: "tile-label", text: card.title }),
        el("div", { class: "tile-value", text: card.text }),
        el("div", { class: "tile-foot", text: "No values are shown. Its tickets and launch state are on the Board." })));
    }
  },

  sourceLine(entry, extra = "") {
    return el("p", { class: "provenance-line", text: `Source: ${entry.source}${extra}. n = ${entry.n.value} ${entry.n.unit} (${entry.n.key}).` });
  },

  rowsSection(panel, entry) {
    const chart = el("div", { class: "chart" });
    panel.append(chart);
    const rows = entry.rows.map((r) => ({
      label: r.label, value: r.value, lo: r.lo, hi: r.hi, color: PALETTE[0],
      tip: { title: r.label, rows: [{ color: PALETTE[0], kind: "rect", value: `${fmt(r.value)} ${fmtInterval(r.lo, r.hi)}`, label: `mean [${levelText(r.level)} CI]` },
        ...Object.entries(r.extra || {}).map(([k, v]) => ({ value: fmtSig(v, 4), label: k }))],
      notes: [`${r.provenance.source} › ${r.provenance.key}`, `interval: ${r.provenance.interval_key}`] },
    }));
    const draw = () => barChart(chart, { rows, mode: entry.chart === "dots" ? "dot" : "bar", xTitle: entry.axis_label, ariaLabel: entry.label });
    draw();
    this.redraws.push(draw);
    const extraKeys = entry.rows.length ? Object.keys(entry.rows[0].extra || {}) : [];
    const columns = [{ key: "label", label: "Row" }, ...extraKeys.map((k) => ({ key: k, label: k, num: true })),
      { key: "mean", label: "Mean", num: true }, { key: "ci", label: "95% CI", num: true }, { key: "n", label: "n", num: true }];
    const tableRows = entry.rows.map((r) => ({ label: r.label, ...Object.fromEntries(extraKeys.map((k) => [k, fmtSig(r.extra[k], 4)])),
      mean: this.prov(fmt(r.value), r), ci: fmtInterval(r.lo, r.hi), n: entry.n.value }));
    panel.append(el("ul", { class: "row-why" }, entry.rows.filter((r) => r.sentence).map((r) => el("li", { text: r.sentence }))));
    panel.append(el("details", { class: "table-view" }, el("summary", { text: "Table" }), el("div", {}, table(columns, tableRows))));
    panel.append(this.sourceLine(entry, `; interval ${entry.rows[0] ? entry.rows[0].method : ""}`));
  },

  linesSection(panel, entry) {
    const leg = el("div", { class: "legend" });
    const chart = el("div", { class: "chart" });
    panel.append(leg, chart);
    const series = entry.series.map((s, i) => ({ key: s.name, label: s.label, color: PALETTE[i % PALETTE.length],
      points: s.points.map((p) => ({ x: p.x, y: p.value, lo: p.lo, hi: p.hi })) }));
    legend(leg, series);
    const xs = entry.series[0].points.map((p) => p.x);
    const draw = () => lineChart(chart, { series, whiskers: true, directLabels: true, height: 300, xTicks: xs, xTitle: entry.x_label,
      yTitle: entry.axis_label, tooltipTitle: (x) => `σ = ${x} · mean [95% CI] over ${entry.n.value} seeds`, ariaLabel: entry.label });
    draw();
    this.redraws.push(draw);
    const columns = [{ key: "x", label: entry.x_label, num: true }, ...series.map((s) => ({ key: s.key, label: s.label, num: true }))];
    const rows = xs.map((x, i) => ({ x, ...Object.fromEntries(entry.series.map((s) => [s.name, valueCell(s.points[i].value, s.points[i].lo, s.points[i].hi)])) }));
    panel.append(el("details", { class: "table-view", open: true }, el("summary", { text: "Table" }), el("div", {}, table(columns, rows))));
    panel.append(this.sourceLine(entry, `; interval ${entry.series[0].points[0].method}`));
  },

  claimSection(panel, entry) {
    const boxes = el("div", { class: "field-grid" });
    for (const f of entry.fields) {
      boxes.append(el("div", { class: "field-box" },
        el("div", { class: "fb-label", text: f.label }),
        el("div", { class: "fb-value" }, this.prov(fmt(f.value, 3), f)),
        el("div", { class: "fb-interval", text: `${levelText(f.level)} interval ${fmtInterval(f.lo, f.hi, 3)}` }),
        f.sentence ? el("div", { class: "fb-why", text: f.sentence }) : null));
    }
    panel.append(boxes);
    const charts = el("div", { class: "two-up" });
    const left = el("div", {}, el("h4", { text: "E and E_null, median log error" }), el("div", { class: "chart" }));
    const right = el("div", {}, el("h4", { text: "D = E − E_null against 0" }), el("div", { class: "chart" }));
    charts.append(left, right);
    panel.append(charts);
    const toRow = (f) => ({ label: f.name, value: f.value, lo: f.lo, hi: f.hi, color: PALETTE[0],
      tip: { title: f.label, rows: [{ value: `${fmt(f.value, 3)} ${fmtInterval(f.lo, f.hi, 3)}`, label: `${levelText(f.level)} interval` }],
        notes: [`${f.provenance.source} › ${f.provenance.key}`, `interval: ${f.provenance.interval_source} › ${f.provenance.interval_key}`, f.method] } });
    const errors = entry.fields.filter((f) => f.name !== "D").map(toRow);
    const d = entry.fields.filter((f) => f.name === "D").map(toRow);
    const draw = () => {
      barChart(left.querySelector(".chart"), { rows: errors, mode: "dot", xTitle: "median |log(σ̂ / σ_pred)|", format: (v) => fmt(v, 3), ariaLabel: "E and E_null with intervals" });
      barChart(right.querySelector(".chart"), { rows: d, mode: "dot", ref: 0, xTitle: "D", format: (v) => fmt(v, 3), ariaLabel: "D with its interval against zero" });
    };
    draw();
    this.redraws.push(draw);
    if (entry.sentence) {
      panel.append(el("blockquote", { class: "claim-quote" }, this.prov(entry.sentence.text, { source: entry.sentence.source, key: entry.sentence.key })));
    }
    if (entry.caveat) {
      panel.append(el("div", { class: "caveat" }, el("strong", { text: "Caveat: " }), entry.caveat.text,
        entry.caveat.sources.length ? el("div", { class: "muted", style: "margin-top:4px" },
          "Exploratory rescorings, not preregistered: ",
          entry.caveat.sources.map((c, i) => [i ? "; " : "", this.prov(`${c.label} ${c.value}`, { source: c.source, key: c.key })])) : null));
    }
    const columns = [{ key: "q", label: "Quantity" }, { key: "v", label: "Value", num: true }, { key: "ci", label: "Interval", num: true }, { key: "m", label: "Interval method" }];
    const rows = entry.fields.map((f) => ({ q: f.label, v: fmt(f.value, 4), ci: `${levelText(f.level)} ${fmtInterval(f.lo, f.hi, 4)}`, m: f.method }));
    panel.append(el("details", { class: "table-view", open: true }, el("summary", { text: "Table" }), el("div", {}, table(columns, rows))));
    panel.append(this.sourceLine(entry));
  },

  scatterSection(panel, entry) {
    const boxes = el("div", { class: "field-grid" });
    for (const f of entry.fields) {
      boxes.append(el("div", { class: "field-box" }, el("div", { class: "fb-label", text: f.label }),
        el("div", { class: "fb-value" }, this.prov(fmt(f.value, 4), f)),
        el("div", { class: "fb-interval", text: `${levelText(f.level)} interval ${fmtInterval(f.lo, f.hi, 4)}` })));
    }
    if (entry.margin) {
      boxes.append(el("div", { class: "field-box" }, el("div", { class: "fb-label", text: "Preregistered margin on ρ (a constant, not an estimate)" }),
        el("div", { class: "fb-value" }, this.prov(`± ${fmtSig(entry.margin.value)}`, { source: entry.margin.source, key: entry.margin.key })),
        el("div", { class: "fb-interval", text: "drawn below as the band around y = x" })));
    }
    if (entry.cells) {
      boxes.append(el("div", { class: "field-box" }, el("div", { class: "fb-label", text: "Cells and replicates" }),
        el("div", { class: "fb-value" }, this.prov(`${entry.cells.value} cells`, { source: entry.cells.source, key: entry.cells.key })),
        el("div", { class: "fb-interval", text: `n = ${entry.n.value} ${entry.n.unit}` })));
    }
    panel.append(boxes);
    const chart = el("div", { class: "chart" });
    panel.append(chart);
    const points = entry.points.map((p, i) => ({ x: p.x, y: p.y, tip: {
      title: `Cell ${i + 1}: class sizes ${(p.meta.class_sizes || []).join(" ")}`,
      rows: [{ color: PALETTE[0], value: fmtSig(p.x, 4), label: "predicted gap" }, { value: fmtSig(p.y, 4), label: "measured gap, mean" }],
      notes: [`κ ${p.meta.kappa}, δ ${p.meta.delta}, λ ${p.meta.lam}, delay ${p.meta.delay}`, `${entry.source} › ${p.key}`] } }));
    const margin = entry.margin ? entry.margin.value : null;
    const draw = () => scatter(chart, { points, band: margin, bandLabel: margin != null ? `± ${fmtSig(margin * 100)}% of y = x` : null,
      xTitle: entry.x_label, yTitle: entry.y_label, ariaLabel: entry.label });
    draw();
    this.redraws.push(draw);
    const columns = [{ key: "i", label: "Cell", num: true }, { key: "sizes", label: "Class sizes" }, { key: "k", label: "κ", num: true },
      { key: "d", label: "δ", num: true }, { key: "l", label: "λ", num: true }, { key: "delay", label: "Delay", num: true },
      { key: "x", label: "Predicted", num: true }, { key: "y", label: "Measured", num: true }];
    const rows = entry.points.map((p, i) => ({ i: i + 1, sizes: (p.meta.class_sizes || []).join(" "), k: p.meta.kappa, d: p.meta.delta,
      l: p.meta.lam, delay: p.meta.delay, x: fmtSig(p.x, 5), y: fmtSig(p.y, 5) }));
    panel.append(el("details", { class: "table-view" }, el("summary", { text: `Table (${rows.length} cells)` }), el("div", {}, table(columns, rows))));
    panel.append(this.sourceLine(entry, `; keys ${entry.points_keys.x} and ${entry.points_keys.y} per cell`));
  },

  equivalenceSection(panel, entry) {
    const p = entry.primary;
    const margin = entry.margin.value;
    const boxes = el("div", { class: "field-grid" });
    const box = (label, value, interval, why) => el("div", { class: "field-box" }, el("div", { class: "fb-label", text: label }),
      el("div", { class: "fb-value" }, value), el("div", { class: "fb-interval", text: interval }), why ? el("div", { class: "fb-why", text: why }) : null);
    boxes.append(
      box("Verdict, by the preregistered rule", this.prov(entry.verdict.text, { source: entry.source, key: entry.verdict.key }), `margin m = ${margin}`,
        "The 90% interval must lie inside ±m and the 95% interval must contain 0."),
      box("d = OC-SAC − SAC, noise 0", this.prov(fmtSigned(p.mean, 4), { source: entry.source, key: p.keys.mean }),
        `95% ${fmtInterval(p.ci95[0], p.ci95[1], 4, fmtSigned)} · 90% ${fmtInterval(p.ci90[0], p.ci90[1], 4, fmtSigned)}`,
        `IQM ${fmtSigned(p.iqm, 4)}; OC-SAC lower on ${p.seeds_oc_sac_lower} of ${p.n} seeds; sign-flip p = ${fmt(p.sign_flip_p, 3)}.`),
      box("Seeds", this.prov(`${p.n}`, { source: entry.source, key: entry.n.key }), entry.n.unit, "Fresh test seeds, paired across the two agents."));
    panel.append(boxes);
    panel.append(el("div", { class: "flags" }, entry.flags.items.map((f) => el("span", { class: "flag", text: f }))));
    panel.append(el("blockquote", { class: "claim-quote" }, this.prov(entry.sentence.text, { source: entry.sentence.source, key: entry.sentence.key })));
    panel.append(el("div", { class: "caveat" }, el("strong", { text: "Caveat: " }), entry.caveat.text));
    const chart = el("div", { class: "chart" });
    panel.append(el("h4", { class: "section-gap", text: `Every comparison against zero (the preregistered margin is ±${margin}, outside this axis)` }), chart);
    const arms = [p, ...entry.matched, entry.secondary];
    const rows = arms.map((a) => ({ label: a.label, value: a.mean, lo: a.ci95[0], hi: a.ci95[1], color: a === p ? PALETTE[0] : PALETTE[1],
      tip: { title: a.label, rows: [{ value: `${fmtSigned(a.mean, 4)} ${fmtInterval(a.ci95[0], a.ci95[1], 4, fmtSigned)}`, label: "mean [95% CI]" }], notes: a.sentence } }));
    const draw = () => {
      barChart(chart, { rows, mode: "dot", ref: 0, xTitle: "d = OC-SAC − SAC in expected failure (lower favours OC-SAC)", format: (v) => fmtSigned(v, 4),
        ariaLabel: "Paired differences with 95% intervals" });
      const svg = chart.querySelector("svg");
      if (!svg) return;
      const bounds = [...svg.querySelectorAll("line.ref")];
      if (bounds.length) bounds[0].setAttribute("stroke-dasharray", "none");
    };
    draw();
    this.redraws.push(draw);
    panel.append(el("ul", { class: "row-why" }, arms.map((a) => el("li", { text: a.sentence }))));
    const agentCols = [{ key: "agent", label: "Agent" }, { key: "noise", label: "Noise", num: true }, { key: "mean", label: "Expected failure", num: true },
      { key: "iqm", label: "IQM", num: true }, { key: "learned", label: "Learned", num: true }, { key: "share", label: "Share of replanner's gain", num: true }];
    const agentRows = entry.agents.map((a) => ({ agent: a.label, noise: a.noise, mean: valueCell(a.mean, a.ci95[0], a.ci95[1]), iqm: fmt(a.iqm),
      learned: `${a.learned} of ${a.runs}`, share: valueCell(a.share, a.share_ci95[0], a.share_ci95[1], 3) }));
    panel.append(el("h4", { class: "section-gap", text: "Each agent at its own selected temperature" }), el("div", { class: "table-wrap" }, table(agentCols, agentRows)));
    if (entry.class_entropy && entry.class_entropy.available) {
      const ceCols = [{ key: "arm", label: "Arm" }, { key: "agent", label: "Agent" }, { key: "noise", label: "Noise", num: true },
        { key: "h", label: "Class entropy, nats", num: true }, { key: "runs", label: "Runs", num: true }];
      const ceRows = entry.class_entropy.rows.map((r) => ({ arm: r.arm, agent: r.label, noise: r.noise, h: valueCell(r.mean, r.lo, r.hi, 3), runs: `${r.done} of ${r.total}` }));
      panel.append(el("h4", { class: "section-gap", text: "How much mechanism diversity each agent kept (descriptive)" }),
        el("div", { class: "table-wrap" }, table(ceCols, ceRows)),
        el("p", { class: "provenance-line", text: `Source: ${entry.class_entropy.source}` }));
    }
    panel.append(this.sourceLine(entry));
  },

  redraws: [],
};

/* ------------------------------------------------------------------ start-up */

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (currentTab === "sim" && Sim.run) Sim.renderAll();
    if (currentTab === "caps") Caps.redraws.forEach((draw) => draw());
  }, 150);
});
window.addEventListener("hashchange", route);
document.addEventListener("DOMContentLoaded", () => {
  byId("play").addEventListener("click", () => Sim.togglePlayback());
  byId("scrubber").addEventListener("input", (e) => {
    if (!Sim.run || !Sim.run.done) return;
    Sim.stopPlayback();
    Sim.setQuarter(Number(e.target.value));
  });
  byId("board-refresh").addEventListener("click", () => Board.load());
  route();
});
