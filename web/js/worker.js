// Inference worker: downloads a LiCSAR interferogram, reads the GeoTIFFs, multilooks and
// tiles it like training, runs the ONNX model with ONNX Runtime Web (WebAssembly) and
// stitches the per-pixel probabilities. Mirrors geoml.serving.engine.Predictor.predict_raster.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { fromArrayBuffer } from "https://cdn.jsdelivr.net/npm/geotiff@3.0.5/+esm";
import { feather, multilook, starts } from "./raster.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1))
  : 1;

let session = null;
let card = null;

const post = (type, data = {}, transfer = []) => self.postMessage({ type, ...data }, transfer);

async function fetchBytes(url, stage) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} while downloading ${url.split("/").pop()}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post("progress", { stage, loaded, total });
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out.buffer;
}

async function ensureModel(base) {
  if (session) return;
  card = await (await fetch(`${base}model.json`)).json();
  const bytes = await fetchBytes(`${base}model.onnx`, "model");
  post("status", { stage: "compile", text: "Preparing the model" });
  session = await ort.InferenceSession.create(new Uint8Array(bytes), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  post("ready", { card, threads: ort.env.wasm.numThreads });
}

async function readTiff(buffer, name) {
  const tiff = await fromArrayBuffer(buffer);
  const image = await tiff.getImage();
  const rasters = await image.readRasters();
  return {
    data: rasters[0],
    width: image.getWidth(),
    height: image.getHeight(),
    origin: image.getOrigin(),
    resolution: image.getResolution(),
    name,
  };
}

async function run(msg) {
  await ensureModel(msg.modelBase);
  const t0 = performance.now();
  const phaseBuf = msg.phaseFile ? await msg.phaseFile.arrayBuffer() : await fetchBytes(msg.phaseUrl, "phase");
  const cohBuf = msg.cohFile ? await msg.cohFile.arrayBuffer() : await fetchBytes(msg.cohUrl, "coherence");
  const tDownload = performance.now();

  post("status", { stage: "decode", text: "Reading the GeoTIFFs" });
  const P = await readTiff(phaseBuf, "phase");
  const C = await readTiff(cohBuf, "coherence");
  if (!(P.data instanceof Float32Array)) throw new Error("The phase file must be float32 radians (*.geo.diff_pha.tif).");
  if (!(C.data instanceof Uint8Array)) throw new Error("The coherence file must be uint8 (*.geo.cc.tif).");
  if (P.width !== C.width || P.height !== C.height) throw new Error("Phase and coherence are on different grids.");

  const f = card.multilook;
  const ml = multilook(P.data, C.data, P.width, P.height, f);
  const t = card.tile;
  const overlap = Math.floor(t / 6);
  const H = Math.max(ml.h, t);
  const W = Math.max(ml.w, t);
  const corners = [];
  for (const r of starts(H, t, t - overlap)) for (const c of starts(W, t, t - overlap)) corners.push([r, c]);
  const weights = feather(t, overlap);
  const sum = new Float32Array(H * W);
  const wsum = new Float32Array(H * W);
  const spec = card.preprocessing.coherence;
  const phaseIn = new Float32Array(2 * t * t);
  const cohIn = new Float32Array(t * t);
  const tiles = [];
  const tInfer = performance.now();

  for (let k = 0; k < corners.length; k++) {
    const [r, c] = corners[k];
    for (let y = 0; y < t; y++) {
      const yy = r + y;
      for (let x = 0; x < t; x++) {
        const xx = c + x;
        const inside = yy < ml.h && xx < ml.w;
        const ph = inside ? ml.phase[yy * ml.w + xx] : 0;
        const co = inside ? ml.coh[yy * ml.w + xx] : 0;
        const i = y * t + x;
        phaseIn[i] = Math.sin(ph);
        phaseIn[t * t + i] = Math.cos(ph);
        cohIn[i] = (co / spec.scale - spec.mean) / spec.std;
      }
    }
    const out = await session.run({
      phase: new ort.Tensor("float32", phaseIn, [1, 2, t, t]),
      coherence: new ort.Tensor("float32", cohIn, [1, 1, t, t]),
    });
    const logits = out.cls_logits.data;
    const m = Math.max(logits[0], logits[1]);
    const e0 = Math.exp(logits[0] - m);
    const e1 = Math.exp(logits[1] - m);
    const seg = out.seg_logits.data;
    for (let y = 0; y < t; y++) {
      const row = (r + y) * W + c;
      for (let x = 0; x < t; x++) {
        const i = y * t + x;
        const s = 1 / (1 + Math.exp(-seg[i]));
        sum[row + x] += s * weights[i];
        wsum[row + x] += weights[i];
      }
    }
    tiles.push({ row: r, col: c, probability: e1 / (e0 + e1) });
    post("progress", { stage: "tiles", loaded: k + 1, total: corners.length, elapsed: performance.now() - tInfer });
  }

  const prob = new Float32Array(ml.w * ml.h);
  for (let y = 0; y < ml.h; y++) {
    for (let x = 0; x < ml.w; x++) prob[y * ml.w + x] = sum[y * W + x] / Math.max(wsum[y * W + x], 1e-6);
  }
  const probability = Math.max(...tiles.map((x) => x.probability));
  const [left, top] = P.origin;
  const [rx, ry] = P.resolution;
  post(
    "result",
    {
      result: {
        probability,
        detected: probability >= card.threshold,
        threshold: card.threshold,
        tiles,
        tile: t,
        multilook: f,
        w: ml.w,
        h: ml.h,
        phase: ml.phase,
        coh: ml.coh,
        prob,
        full: { width: P.width, height: P.height, left, top, rx, ry },
        bounds: { west: left, north: top, east: left + ml.w * f * rx, south: top + ml.h * f * ry },
        seconds: { download: (tDownload - t0) / 1000, inference: (performance.now() - tInfer) / 1000 },
        threads: ort.env.wasm.numThreads,
      },
    },
    [ml.phase.buffer, ml.coh.buffer, prob.buffer],
  );
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "load") await ensureModel(msg.modelBase);
    else if (msg.type === "run") await run(msg);
  } catch (err) {
    post("error", { message: err && err.message ? err.message : String(err) });
  }
};
