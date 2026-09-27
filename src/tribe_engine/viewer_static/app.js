// Brain viewer: wires reels, video playback, the WebGL brain and the charts.
import { BrainView, decodeBase64 } from "./brain.js";
import { LineChart } from "./charts.js";

// Fixed categorical order: group i always wears series slot i+1.
const GROUP_COLOR_VARS = Array.from({ length: 8 }, (_, i) => `--series-${i + 1}`);
const INT8_MAX = 127;
const CAPTION_LOOKBACK_S = 2.5;
const CAPTION_LOOKAHEAD_S = 0.05;
const CAPTION_MAX_WORDS = 12;
const REDRAW_EPSILON_S = 1 / 120;
const SYNC_ECHO_MS = 400;
const STAT_DECIMALS = 4;
const TABLE_DECIMALS = 3;

const $ = (selector) => document.querySelector(selector);
const selectA = $("#reel-a");
const selectB = $("#reel-b");
const syncBox = $("#sync");
const thresholdInput = $("#threshold");
const thresholdOut = $("#threshold-out");
const panelsRoot = $("#panels");
const statusLine = $("#status");
const template = $("#panel-template");

const state = {
  mesh: null,
  reels: [],
  panels: [],
  threshold: Number(thresholdInput.value) / 100,
  renderToken: 0,
};

class Panel {
  constructor(meta, data) {
    this.meta = meta;
    this.data = data;
    this.root = template.content.firstElementChild.cloneNode(true);
    this.frames = new Int8Array(decodeBase64(data.preds).buffer);
    this.values = new Float32Array(data.n_vertices);
    const step = data.starts.length > 1 ? data.starts[1] - data.starts[0] : 1;
    this.duration = data.starts[data.starts.length - 1] + step;
    this.clock = 0;
    this.playing = false;
    this.lastTime = -1;
    this.lastThreshold = -1;
    this.ignoreSyncUntil = 0;
    this.destroyed = false;
    this.video = this.find("video");
  }

  find(selector) {
    return this.root.querySelector(selector);
  }

  // Call after the panel is in the document so canvases have a size.
  init(mesh) {
    this.find(".reel-title").textContent = this.data.id;
    this.fillStats();
    renderMarkdown(this.find(".report-body"), this.data.report ?? "No report yet. Run `tribe report <reel-id>`.");
    this.fillTable();
    this.brain = new BrainView(this.find("canvas.brain"), mesh);
    this.buildCharts();
    this.buildLegend();
    this.setupPlayback();
    this.update(true);
  }

  buildCharts() {
    const { starts, overall, groups } = this.data;
    const tooltip = this.find(".tooltip");
    const onSeek = (time) => this.seek(time, true);
    this.overallChart = new LineChart(this.find("canvas.chart-overall"), {
      xs: starts,
      series: [{ id: "overall", label: "Mean activity", colorVar: "--series-1", values: overall.mean }],
      band: {
        lower: overall.mean.map((m, i) => m - overall.std[i]),
        upper: overall.mean.map((m, i) => m + overall.std[i]),
        colorVar: "--series-1",
      },
      tooltip,
      onSeek,
    });
    this.groupChart = new LineChart(this.find("canvas.chart-groups"), {
      xs: starts,
      series: groups.map((g, i) => ({ id: g.id, label: g.label, colorVar: GROUP_COLOR_VARS[i], values: g.values })),
      tooltip,
      onSeek,
    });
  }

  buildLegend() {
    const legend = this.find(".legend");
    this.data.groups.forEach((group, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-pressed", "true");
      const key = document.createElement("span");
      key.className = "key";
      key.style.background = `var(${GROUP_COLOR_VARS[i]})`;
      button.append(key, document.createTextNode(group.label));
      button.addEventListener("click", () => {
        const visible = button.getAttribute("aria-pressed") !== "true";
        button.setAttribute("aria-pressed", String(visible));
        this.groupChart.setHidden(group.id, !visible);
      });
      legend.append(button);
    });
  }

  setupPlayback() {
    const timeline = this.find(".timeline");
    timeline.max = String(this.duration);
    timeline.addEventListener("input", () => this.seek(Number(timeline.value), true));
    this.find(".play").addEventListener("click", () => this.toggle());
    if (!this.meta.has_video) {
      this.video.hidden = true;
      this.find(".no-video").hidden = false;
      this.video = null;
      return;
    }
    this.video.src = `/video/${encodeURIComponent(this.data.id)}`;
    this.video.addEventListener("play", () => this.onVideoEvent("play"));
    this.video.addEventListener("pause", () => this.onVideoEvent("pause"));
    this.video.addEventListener("seeked", () => this.onVideoEvent("seek"));
    this.video.addEventListener("click", () => this.toggle());
    this.video.addEventListener("error", () => showStatus(`Could not play the video for ${this.data.id}.`));
  }

  onVideoEvent(type) {
    if (this.destroyed) return; // late events from a panel that was replaced
    this.refreshButton();
    this.update(true);
    if (performance.now() < this.ignoreSyncUntil) return;
    broadcast(this, type);
  }

  time() {
    return this.video ? this.video.currentTime : this.clock;
  }

  isPlaying() {
    return this.video ? !this.video.paused && !this.video.ended : this.playing;
  }

  toggle() {
    if (this.isPlaying()) this.pause(true);
    else this.play(true);
  }

  play(fromUser = false) {
    if (this.video) {
      this.video.play().catch((error) => showStatus(`Playback blocked for ${this.data.id}: ${error.message}`));
    } else {
      if (this.clock >= this.duration) this.clock = 0;
      this.playing = true;
      if (fromUser) broadcast(this, "play");
    }
    this.refreshButton();
  }

  pause(fromUser = false) {
    if (this.video) {
      this.video.pause();
    } else {
      this.playing = false;
      if (fromUser) broadcast(this, "pause");
    }
    this.refreshButton();
  }

  seek(time, fromUser = false) {
    const clamped = Math.min(Math.max(time, 0), this.duration);
    if (this.video) {
      this.video.currentTime = clamped;
    } else {
      this.clock = clamped;
      if (fromUser) broadcast(this, "seek");
    }
    this.update(true);
  }

  refreshButton() {
    const button = this.find(".play");
    const label = this.isPlaying() ? "Pause" : "Play";
    button.textContent = label;
    button.setAttribute("aria-label", label);
  }

  // Internal clock for reels whose video is missing.
  advance(seconds) {
    if (this.video || !this.playing) return;
    this.clock = Math.min(this.clock + seconds, this.duration);
    if (this.clock >= this.duration) {
      this.playing = false;
      this.refreshButton();
    }
  }

  update(force = false) {
    const time = this.time();
    const unchanged = Math.abs(time - this.lastTime) < REDRAW_EPSILON_S && this.lastThreshold === state.threshold;
    if (!force && unchanged) return;
    this.lastTime = time;
    this.lastThreshold = state.threshold;
    this.interpolate(time);
    this.brain.draw(this.values, state.threshold);
    this.overallChart.setPlayhead(time);
    this.groupChart.setPlayhead(time);
    this.renderCaption(time);
    this.find(".timeline").value = String(time);
    this.find(".time").textContent = `${time.toFixed(1)} s`;
  }

  // Blend the two predicted seconds around `time` so activity moves smoothly.
  interpolate(time) {
    const { starts, scale, display_max: displayMax, n_vertices: n } = this.data;
    let i = 0;
    while (i < starts.length - 1 && starts[i + 1] <= time) i += 1;
    const next = Math.min(i + 1, starts.length - 1);
    const span = starts[next] - starts[i];
    const f = span > 0 ? Math.min(Math.max((time - starts[i]) / span, 0), 1) : 0;
    const factor = scale / INT8_MAX / (displayMax || 1);
    const a = i * n;
    const b = next * n;
    for (let v = 0; v < n; v += 1) {
      this.values[v] = (this.frames[a + v] * (1 - f) + this.frames[b + v] * f) * factor;
    }
  }

  renderCaption(time) {
    const words = this.data.words
      .filter((w) => w.start <= time + CAPTION_LOOKAHEAD_S && w.end >= time - CAPTION_LOOKBACK_S)
      .slice(-CAPTION_MAX_WORDS);
    const nodes = words.map((w) => {
      const element = document.createElement(w.start <= time && time <= w.end ? "mark" : "span");
      element.textContent = `${w.text} `;
      return element;
    });
    this.find(".caption").replaceChildren(...nodes);
  }

  fillStats() {
    const { stats } = this.data;
    for (const element of this.root.querySelectorAll("[data-stat]")) {
      const value = stats[element.dataset.stat];
      element.textContent = element.dataset.stat === "timesteps" ? String(value) : value.toFixed(STAT_DECIMALS);
    }
  }

  fillTable() {
    const { starts, groups, overall } = this.data;
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    for (const label of ["Second", ...groups.map((g) => g.label), "Mean"]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = label;
      head.append(th);
    }
    const body = table.createTBody();
    starts.forEach((start, i) => {
      const row = body.insertRow();
      row.insertCell().textContent = String(start);
      for (const value of [...groups.map((g) => g.values[i]), overall.mean[i]]) {
        row.insertCell().textContent = value.toFixed(TABLE_DECIMALS);
      }
    });
    this.find(".table-body").replaceChildren(table);
  }

  refreshTheme() {
    this.brain.readTheme();
    this.overallChart.readTheme();
    this.groupChart.readTheme();
    this.update(true);
  }

  destroy() {
    this.destroyed = true;
    this.video?.pause();
    this.video?.removeAttribute("src");
    this.video?.load(); // release the network stream
    this.brain?.destroy();
    this.overallChart?.destroy();
    this.groupChart?.destroy();
  }
}

function broadcast(source, type) {
  if (!syncBox.checked) return;
  for (const panel of state.panels) {
    if (panel === source) continue;
    panel.ignoreSyncUntil = performance.now() + SYNC_ECHO_MS;
    if (type === "play") panel.play();
    else if (type === "pause") panel.pause();
    else panel.seek(source.time());
  }
}

function showStatus(message) {
  statusLine.hidden = false;
  statusLine.textContent = message;
}

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  return response.json();
}

function fillSelect(select, reels, selected, allowNone = false) {
  const options = reels.map((reel) => {
    const option = document.createElement("option");
    option.value = reel.id;
    option.textContent = reel.has_video ? reel.id : `${reel.id} (no video)`;
    return option;
  });
  if (allowNone) {
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "None";
    options.unshift(none);
  }
  select.replaceChildren(...options);
  select.value = selected;
}

async function renderPanels() {
  const token = ++state.renderToken;
  showStatus("Loading reel…");
  const ids = [...new Set([selectA.value, selectB.value].filter(Boolean))];
  const payloads = await Promise.all(ids.map((id) => getJson(`/api/reel/${encodeURIComponent(id)}`)));
  if (token !== state.renderToken) return; // a newer selection won the race
  state.panels.forEach((panel) => panel.destroy());
  state.panels = [];
  panelsRoot.replaceChildren();
  payloads.forEach((data) => {
    const panel = new Panel(state.reels.find((reel) => reel.id === data.id), data);
    panelsRoot.append(panel.root);
    panel.init(state.mesh);
    state.panels.push(panel);
  });
  syncBox.disabled = state.panels.length < 2;
  if (syncBox.disabled) syncBox.checked = false;
  statusLine.hidden = true;
}

// Minimal, injection-safe markdown: headings, bullets, quotes, **bold**, `code`.
function renderMarkdown(container, text) {
  container.replaceChildren();
  let list = null;
  for (const raw of text.split("\n")) {
    const lineText = raw.trim();
    // Qwen often writes section titles as a line that is entirely bold.
    const heading = lineText.match(/^#{1,6}\s+(.*)$/) ?? lineText.match(/^\*\*([^*]+)\*\*:?$/);
    const bullet = lineText.match(/^(?:[-*]|\d+\.)\s+(.*)$/);
    const quote = lineText.match(/^>\s?(.*)$/);
    if (bullet) {
      if (!list) container.append((list = document.createElement("ul")));
      list.append(inline("li", bullet[1]));
      continue;
    }
    list = null;
    if (!lineText) continue;
    if (lineText === "---") container.append(document.createElement("hr"));
    else if (heading) container.append(inline("h4", heading[1]));
    else if (quote) container.append(inline("blockquote", quote[1]));
    else container.append(inline("p", lineText));
  }
}

function inline(tag, text) {
  const element = document.createElement(tag);
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      element.append(strong);
    } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      const code = document.createElement("code");
      code.textContent = part.slice(1, -1);
      element.append(code);
    } else {
      element.append(document.createTextNode(part));
    }
  }
  return element;
}

let lastFrame = performance.now();
function tick(now) {
  const seconds = (now - lastFrame) / 1000;
  lastFrame = now;
  for (const panel of state.panels) {
    panel.advance(seconds);
    panel.update();
  }
  requestAnimationFrame(tick);
}

const reportError = (error) => showStatus(`Could not load the viewer: ${error.message}`);

async function main() {
  const [reels, mesh] = await Promise.all([getJson("/api/reels"), getJson("/api/mesh")]);
  state.reels = reels;
  state.mesh = mesh;
  fillSelect(selectA, reels, reels[0]?.id ?? "");
  fillSelect(selectB, reels, "", true);
  selectA.addEventListener("change", () => renderPanels().catch(reportError));
  selectB.addEventListener("change", () => renderPanels().catch(reportError));
  thresholdInput.addEventListener("input", () => {
    state.threshold = Number(thresholdInput.value) / 100;
    thresholdOut.textContent = `${thresholdInput.value}%`;
  });
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => {
    state.panels.forEach((panel) => panel.refreshTheme());
  });
  await renderPanels();
  requestAnimationFrame(tick);
}

main().catch(reportError);
