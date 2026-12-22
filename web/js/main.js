import { heatRgba, phaseToRgba, roundHalfEven } from "./raster.js";

const CEDA = "https://dap.ceda.ac.uk/neodc/comet/data/licsar_products";
const MODEL_BASE = new URL("../model/", import.meta.url).href;
const $ = (sel) => document.querySelector(sel);

const state = {
  pairs: [],
  frames: {},
  previewScale: 0.3,
  gallery: null,
  metrics: null,
  card: null,
  worker: null,
  running: false,
  map: null,
  overlays: {},
  last: null,
};
window.geomlDemo = state; // handy for inspecting a run from the console

const fmtDate = (d) => {
  const date = new Date(`${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}T00:00:00Z`);
  return date.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
};
const fmtPair = (a, b) => `${fmtDate(a)} → ${fmtDate(b)}`;
const typeName = (t) => (t === "Mogi" ? "Mogi source" : t.toLowerCase());
const labelText = (label, types) =>
  label ? `deformation${types && types.length ? `: ${types.map(typeName).join(", ")}` : ""}` : "no deformation";
const mb = (bytes) => (bytes / 2 ** 20).toFixed(1);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

// ------------------------------------------------------------------- static sections

function renderStats() {
  const s = state.gallery.summary;
  const v = state.metrics.variants;
  const int8 = v.int8;
  const items = [
    [int8.auroc.toFixed(3), "AUROC on held-out frames"],
    [int8.f1.toFixed(2), `F1 at the tuned threshold (${s.true_positives} of ${s.positives} found)`],
    [`${int8.size_mb} MB`, `int8 model, ${(v.fp32.size_mb / int8.size_mb).toFixed(1)}× smaller than fp32`],
    [`${(v.fp32.seconds_per_tile_1_thread / int8.seconds_per_tile_1_thread).toFixed(1)}×`, "faster per tile than fp32 on one CPU thread"],
    ["0", "servers or GPUs involved"],
  ];
  $("#stats").innerHTML = items.map(([b, t]) => `<div class="stat"><b>${b}</b><span>${t}</span></div>`).join("");
  $("#model-size").textContent = `${int8.size_mb} MB`;
}

function renderGallery() {
  const { summary: s, items } = state.gallery;
  $("#gallery-intro").textContent =
    `${s.windows} windows from the held-out test frames, ${s.positives} of them with expert-labelled deformation. ` +
    `The int8 model at the validation-tuned threshold finds ${s.true_positives}, misses ${s.false_negatives}, ` +
    `raises ${s.false_positives} false alarms and stays quiet on ${s.true_negatives}. Shown: the best hit in each ` +
    `frame, the next best hits, a typical miss, the strongest false alarm and two random quiet windows, picked by ` +
    `fixed rules rather than by eye. Each window is about ${Math.round(items[0].km)} km across.`;
  const badge = { hit: "hit", missed: "missed", "false alarm": "alarm", "correctly quiet": "quiet" };
  const notes = {
    missed: "The model scores it below the threshold.",
    "false alarm": "Labelled as no deformation. Atmospheric delays and signals the labels leave out both cause alarms like this.",
  };
  $("#cards").innerHTML = items
    .map(
      (it) => `
    <figure class="card" id="g-${it.uid}">
      <div class="stack">
        <img src="gallery/${it.uid}_phase.webp" alt="Wrapped phase, ${esc(it.region)}, ${fmtPair(it.primary, it.secondary)}" loading="lazy">
        <img class="model" src="gallery/${it.uid}_model.png" alt="" loading="lazy">
        <img class="expert" src="gallery/${it.uid}_expert.png" alt="" loading="lazy">
      </div>
      <figcaption>
        <span class="badge ${badge[it.outcome]}">${it.outcome}</span>
        <span class="where">${esc(it.region)}</span>
        <span class="meta">${fmtPair(it.primary, it.secondary)}</span>
        <span>Expert: ${labelText(it.label, it.types)}</span>
        <span>Model: P = ${it.probability.toFixed(3)}${it.iou !== null ? ` · mask IoU ${it.iou.toFixed(2)}` : ""}</span>
        ${notes[it.outcome] ? `<span class="meta">${notes[it.outcome]}</span>` : ""}
        <button data-frame="${it.frame}" data-pair="${it.primary}_${it.secondary}">Run the whole interferogram</button>
      </figcaption>
    </figure>`,
    )
    .join("");
  $("#cards").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-pair]");
    if (!btn) return;
    selectPair(btn.dataset.frame, btn.dataset.pair);
    $("#live").scrollIntoView({ behavior: "smooth" });
    run();
  });
  const toggle = (id, cls) => $(id).addEventListener("change", (e) => $("#cards").classList.toggle(cls, !e.target.checked));
  toggle("#show-model", "no-model");
  toggle("#show-expert", "no-expert");
}

function renderMetrics() {
  const m = state.metrics;
  $("#results-intro").textContent =
    `The exported model and two smaller versions, all scored on the same ${m.windows} held-out test windows at the ` +
    `threshold tuned on validation (${m.threshold.toFixed(3)}). int8 uses static post-training quantization: ` +
    `per-channel int8 weights and uint8 activations, calibrated on 128 training windows. Timing is one 384-pixel ` +
    `tile on one CPU thread with ONNX Runtime, the closest match to this page's WebAssembly runtime. ` +
    `In this page, on a laptop, a tile takes about 0.5 s and a whole frame (20 tiles) about 12 s.`;
  const rows = [
    ["fp32", "fp32 (exported)"],
    ["fp16-weights", "fp16 weights"],
    ["int8", "int8 (this page)"],
  ];
  const head = ["Model", "Size", "Time / tile", "F1", "AUROC", "AUPRC", "Pixel IoU", "Max Δ P vs fp32", "Decisions changed"];
  const body = rows
    .map(([key, name]) => {
      const v = m.variants[key];
      return `<tr class="${key === "int8" ? "ship" : ""}"><td>${name}</td><td>${v.size_mb} MB</td>
        <td>${Math.round(v.seconds_per_tile_1_thread * 1000)} ms</td><td>${v.f1.toFixed(3)}</td>
        <td>${v.auroc.toFixed(3)}</td><td>${v.auprc.toFixed(3)}</td><td>${v.seg_iou.toFixed(3)}</td>
        <td>${key === "fp32" ? "–" : v.max_abs_prob_diff_vs_fp32.toFixed(3)}</td>
        <td>${key === "fp32" ? "–" : `${v.decisions_changed_vs_fp32} of ${m.windows}`}</td></tr>`;
    })
    .join("");
  $("#metrics").innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${body}</tbody>`;
}

// ----------------------------------------------------------------------- live panel

function fillPairs(frame) {
  const opts = state.pairs
    .filter((p) => p.frame === frame)
    .map((p) => {
      const key = `${p.primary}_${p.secondary}`;
      return `<option value="${key}">${fmtPair(p.primary, p.secondary)} · ${labelText(p.label, p.types)}</option>`;
    });
  $("#pair").innerHTML = opts.join("");
}

function selectPair(frame, key) {
  activateTab("pick");
  $("#frame").value = frame;
  fillPairs(frame);
  $("#pair").value = key;
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-body").forEach((b) => b.classList.toggle("hidden", b.dataset.body !== name));
}

function setupLive() {
  $("#frame").innerHTML = Object.entries(state.frames)
    .map(([f, info]) => `<option value="${f}">${esc(info.region)} (${info.count})</option>`)
    .join("");
  $("#frame").addEventListener("change", (e) => fillPairs(e.target.value));
  const first = "087D_07004_060904";
  selectPair(state.frames[first] ? first : Object.keys(state.frames)[0], "20190313_20190921");
  if (!$("#pair").value) $("#pair").selectedIndex = 0;
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => activateTab(t.dataset.tab)));
  $("#run").addEventListener("click", run);
}

function initMap() {
  const topo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
    maxZoom: 17,
    attribution: 'Map data © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, SRTM · style © <a href="https://opentopomap.org">OpenTopoMap</a> (CC-BY-SA)',
  });
  const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  });
  state.map = L.map("map", { layers: [topo], worldCopyJump: true }).setView([30, -60], 2);
  state.layerControl = L.control.layers({ Topographic: topo, OpenStreetMap: osm }, {}, { collapsed: true }).addTo(state.map);
  state.examples = L.layerGroup().addTo(state.map);
  state.layerControl.addOverlay(state.examples, "Test examples");
  for (const it of state.gallery.items) {
    L.circleMarker(it.center, { radius: 6, color: it.label ? "#ff9d2e" : "#00e5ff", weight: 2, fillOpacity: 0.4 })
      .bindTooltip(`${it.region}<br>${fmtPair(it.primary, it.secondary)}<br>${it.outcome}`)
      .on("click", () => document.getElementById(`g-${it.uid}`).scrollIntoView({ behavior: "smooth", block: "center" }))
      .addTo(state.examples);
  }
}

function request() {
  const tab = document.querySelector(".tab.active").dataset.tab;
  const urls = (frame, primary, secondary) => {
    const pair = `${primary}_${secondary}`;
    const base = `${CEDA}/${parseInt(frame.slice(0, 3), 10)}/${frame}/${pair}/${pair}`;
    return { phaseUrl: `${base}.geo.diff_pha.tif`, cohUrl: `${base}.geo.cc.tif` };
  };
  if (tab === "pick") {
    const frame = $("#frame").value;
    const [primary, secondary] = $("#pair").value.split("_");
    const meta = state.pairs.find((p) => p.frame === frame && p.primary === primary && p.secondary === secondary);
    return { ...urls(frame, primary, secondary), meta, title: `${state.frames[frame].region}, ${fmtPair(primary, secondary)}` };
  }
  if (tab === "custom") {
    const frame = $("#c-frame").value.trim().toUpperCase();
    const primary = $("#c-primary").value.trim();
    const secondary = $("#c-secondary").value.trim();
    if (!/^\d{3}[AD]_\d{5}_\d{6}$/.test(frame)) throw new Error("Frame IDs look like 087D_07004_060904.");
    if (!/^\d{8}$/.test(primary) || !/^\d{8}$/.test(secondary)) throw new Error("Dates are YYYYMMDD, for example 20190313.");
    const meta = state.pairs.find((p) => p.frame === frame && p.primary === primary && p.secondary === secondary);
    return { ...urls(frame, primary, secondary), meta, title: `${frame}, ${fmtPair(primary, secondary)}` };
  }
  const phaseFile = $("#u-phase").files[0];
  const cohFile = $("#u-coh").files[0];
  if (!phaseFile || !cohFile) throw new Error("Choose both a phase and a coherence GeoTIFF.");
  return { phaseFile, cohFile, title: phaseFile.name.replace(/\.geo\.diff_pha\.tif$/, "") };
}

function setProgress(fraction, text) {
  $("#progress").hidden = false;
  $("#bar").style.width = `${Math.round(Math.min(Math.max(fraction, 0), 1) * 100)}%`;
  $("#stage").textContent = text;
}

function getWorker() {
  if (state.worker) return state.worker;
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  const names = { model: "Downloading the model", phase: "Downloading phase", coherence: "Downloading coherence" };
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === "progress") {
      if (msg.stage === "tiles") {
        const per = msg.elapsed / msg.loaded / 1000;
        const eta = Math.round(per * (msg.total - msg.loaded));
        setProgress(msg.loaded / msg.total, `Tile ${msg.loaded} of ${msg.total} · ${per.toFixed(1)} s per tile${eta ? ` · ${eta} s left` : ""}`);
      } else {
        const total = msg.total ? ` of ${mb(msg.total)}` : "";
        setProgress(msg.total ? msg.loaded / msg.total : 0.5, `${names[msg.stage]}: ${mb(msg.loaded)}${total} MB`);
      }
    } else if (msg.type === "status") {
      setProgress(1, msg.text);
    } else if (msg.type === "ready") {
      state.card = msg.card;
    } else if (msg.type === "result") {
      finish(msg.result);
    } else if (msg.type === "error") {
      fail(msg.message);
    }
  };
  worker.onerror = (e) => fail(e.message || "The inference worker failed to start.");
  state.worker = worker;
  return worker;
}

let pending = null;

function run() {
  if (state.running) return;
  let req;
  try {
    req = request();
  } catch (err) {
    fail(err.message);
    return;
  }
  pending = req;
  state.running = true;
  $("#run").disabled = true;
  $("#verdict").innerHTML = `<p class="muted">Working on ${esc(req.title)}…</p>`;
  setProgress(0, "Starting");
  const { meta, title, ...payload } = req;
  getWorker().postMessage({ type: "run", modelBase: MODEL_BASE, ...payload });
}

function fail(message) {
  state.running = false;
  $("#run").disabled = false;
  $("#progress").hidden = true;
  let hint = "";
  if (/HTTP 404/.test(message)) hint = " LiCSAR has no such product: check the frame ID and the dates.";
  else if (/Failed to fetch|NetworkError/i.test(message)) hint = " The download failed: check your connection, or try again in a minute.";
  $("#verdict").innerHTML = `<p class="err">${esc(message)}${hint}</p>`;
}

function toLatLng(full, px, py, s) {
  const x = (px + 0.5) * s - 0.5;
  const y = (py + 0.5) * s - 0.5;
  return [full.top + (y + 0.5) * full.ry, full.left + (x + 0.5) * full.rx];
}

async function canvasUrl(rgba, w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  return URL.createObjectURL(blob);
}

async function finish(r) {
  const req = pending;
  state.last = { ...r, request: { title: req.title, meta: req.meta } };
  state.running = false;
  $("#run").disabled = false;
  setProgress(1, "Drawing the map");

  const map = state.map;
  map.removeLayer(state.examples);
  for (const layer of Object.values(state.overlays)) {
    map.removeLayer(layer);
    state.layerControl.removeLayer(layer);
    if (layer._url && layer._url.startsWith("blob:")) URL.revokeObjectURL(layer._url);
  }
  state.overlays = {};
  const b = r.bounds;
  const bounds = [[b.south, b.west], [b.north, b.east]];
  const phaseUrl = await canvasUrl(phaseToRgba(r.phase, r.coh), r.w, r.h);
  const heatUrl = await canvasUrl(heatRgba(r.prob, r.w, r.h, r.threshold), r.w, r.h);
  state.overlays.phase = L.imageOverlay(phaseUrl, bounds, { opacity: 0.7 }).addTo(map);
  state.overlays.model = L.imageOverlay(heatUrl, bounds, { opacity: 1 }).addTo(map);

  const best = r.tiles.reduce((a, t) => (t.probability > a.probability ? t : a));
  const f = r.multilook;
  const corner = (row, col) => [r.full.top + row * f * r.full.ry, r.full.left + col * f * r.full.rx];
  state.overlays.tile = L.rectangle([corner(best.row, best.col), corner(best.row + r.tile, best.col + r.tile)], {
    color: "#ffffff", weight: 1.5, dashArray: "6 6", fill: false,
  }).addTo(map);

  const meta = req.meta;
  if (meta && meta.polygons.length) {
    const s = r.full.width / roundHalfEven(state.previewScale * r.full.width);
    const rings = meta.polygons.map((p) => {
      const ring = [];
      for (let i = 0; i < p.length; i += 2) ring.push(toLatLng(r.full, p[i], p[i + 1], s));
      return ring;
    });
    state.overlays.expert = L.featureGroup([
      L.polygon(rings, { color: "#000000", weight: 6, opacity: 0.55, fill: false }),
      L.polygon(rings, { color: "#00e5ff", weight: 2.5, fill: false }),
    ]).addTo(map);
  }
  const names = { phase: "Wrapped phase", model: "Model probability", tile: "Strongest tile", expert: "Expert outline" };
  for (const [k, layer] of Object.entries(state.overlays)) state.layerControl.addOverlay(layer, names[k]);
  // Zoom to the strongest tile when something was found, else show the whole frame.
  if (r.detected) map.fitBounds(state.overlays.tile.getBounds(), { padding: [20, 20] });
  else map.fitBounds(bounds, { padding: [10, 10] });

  const above = r.prob.reduce((n, p) => n + (p >= r.threshold), 0);
  const expert = meta ? labelText(meta.label, meta.types) : "not in the test list";
  const agree = meta ? (meta.label === 1) === r.detected : null;
  $("#verdict").innerHTML = `
    <h3 class="${r.detected ? "yes" : "no"}">${r.detected ? "Deformation detected" : "No deformation detected"}</h3>
    <div class="muted">${esc(req.title)}</div>
    <div class="big">${r.probability.toFixed(3)}</div>
    <div class="muted">highest tile score; threshold ${r.threshold.toFixed(3)}</div>
    <dl>
      <dt>Expert label</dt><dd>${expert}${agree === null ? "" : agree ? " ✓" : " ✗"}</dd>
      <dt>Flagged area</dt><dd>${((above / r.prob.length) * 100).toFixed(2)} % of the frame</dd>
      <dt>Grid</dt><dd>${r.w} × ${r.h} after ${f} × ${f} multilook</dd>
      <dt>Tiles</dt><dd>${r.tiles.length} of ${r.tile} px</dd>
      <dt>Download</dt><dd>${r.seconds.download.toFixed(1)} s</dd>
      <dt>Inference</dt><dd>${r.seconds.inference.toFixed(1)} s, ${r.threads} thread${r.threads > 1 ? "s" : ""}</dd>
    </dl>
    <div class="opacity">
      <label>Phase opacity <input type="range" min="0" max="1" step="0.05" value="0.7" data-layer="phase"></label>
      <label>Model opacity <input type="range" min="0" max="1" step="0.05" value="1" data-layer="model"></label>
    </div>
    <p class="muted">Orange to yellow: probability of deformation per pixel, white line at the threshold.
      Cyan: the expert's outline. Dashed: the tile with the highest score.</p>`;
  document.querySelectorAll(".opacity input").forEach((el) =>
    el.addEventListener("input", () => state.overlays[el.dataset.layer].setOpacity(Number(el.value))),
  );
  setProgress(1, `Done: ${r.tiles.length} tiles in ${r.seconds.inference.toFixed(1)} s`);
}

// ---------------------------------------------------------------------------- start

async function main() {
  const [pairsDoc, gallery, metrics] = await Promise.all([
    getJSON("data/pairs.json"),
    getJSON("data/gallery.json"),
    getJSON("data/metrics.json"),
  ]);
  state.pairs = pairsDoc.pairs;
  state.frames = pairsDoc.frames;
  state.previewScale = pairsDoc.preview_scale;
  state.gallery = gallery;
  state.metrics = metrics;
  renderStats();
  renderGallery();
  renderMetrics();
  setupLive();
  initMap();
}

main().catch((err) => {
  document.querySelector(".hero").insertAdjacentHTML("beforeend", `<p class="err">Could not load the demo data: ${esc(err.message)}</p>`);
});
