// Raster helpers shared by the inference worker and the page.
// They mirror the Python code in src/geoml (data/licsar.py and serving/engine.py) step by step,
// so the browser feeds the network exactly what it saw in training.

// numpy and Python round halves to even; Math.round rounds them up.
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Average f x f blocks: complex mean for phase, plain mean for coherence, ignoring pixels
// with coherence 0 (no data). Same as geoml.data.licsar.multilook.
export function multilook(phase, coh, width, height, f) {
  const w = Math.floor(width / f);
  const h = Math.floor(height / f);
  const outPhase = new Float32Array(w * h);
  const outCoh = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let re = 0, im = 0, n = 0, c = 0;
      for (let dy = 0; dy < f; dy++) {
        const row = (y * f + dy) * width + x * f;
        for (let dx = 0; dx < f; dx++) {
          const v = coh[row + dx];
          if (v > 0) {
            const p = phase[row + dx];
            re += Math.cos(p);
            im += Math.sin(p);
            c += v;
            n++;
          }
        }
      }
      if (n > 0) {
        outPhase[y * w + x] = Math.atan2(im, re);
        outCoh[y * w + x] = roundHalfEven(c / n);
      }
    }
  }
  return { phase: outPhase, coh: outCoh, w, h };
}

// Tile corners along one axis, the last one flush with the edge (engine._starts).
export function starts(length, tile, stride) {
  if (length <= tile) return [0];
  const out = [];
  for (let s = 0; s <= length - tile; s += stride) out.push(s);
  if (out[out.length - 1] !== length - tile) out.push(length - tile);
  return out;
}

// Tile weights that fall towards the edges (engine._feather).
export function feather(tile, overlap) {
  const ramp = new Float32Array(tile);
  for (let i = 0; i < tile; i++) {
    const v = Math.min(i + 1, tile - i) / Math.max(overlap, 1);
    ramp[i] = Math.min(Math.max(v, 0.05), 1);
  }
  const out = new Float32Array(tile * tile);
  for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) out[y * tile + x] = ramp[y] * ramp[x];
  return out;
}

// Cyclic colouring of wrapped phase (geoml.data.licsar.phase_to_rgb); no data is transparent.
export function phaseToRgba(phase, coh) {
  const out = new Uint8ClampedArray(phase.length * 4);
  for (let i = 0; i < phase.length; i++) {
    const hue = (phase[i] + Math.PI) / (2 * Math.PI);
    for (let ch = 0; ch < 3; ch++) {
      const k = ([5, 3, 1][ch] + hue * 6) % 6;
      out[i * 4 + ch] = 255 * (1 - Math.min(Math.max(Math.min(k, 4 - k), 0), 1));
    }
    out[i * 4 + 3] = coh && coh[i] === 0 ? 0 : 255;
  }
  return out;
}

// Probability -> warm colours, transparent where low, white line at the threshold.
// Same colours as the gallery images (geoml.demo._heat_rgba).
export function heatRgba(prob, w, h, threshold) {
  const out = new Uint8ClampedArray(w * h * 4);
  const clip = (v) => Math.min(Math.max(v, 0), 1);
  for (let i = 0; i < w * h; i++) {
    const p = clip(prob[i]);
    out[i * 4] = 255 * clip(1.5 * p + 0.2);
    out[i * 4 + 1] = 255 * clip(1.6 * p - 0.5);
    out[i * 4 + 2] = 255 * clip(0.3 - p) * 0.6;
    out[i * 4 + 3] = 255 * clip((p - 0.15) / 0.5) * 0.6;
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (prob[i] < threshold) continue;
      const edge =
        (x > 0 && prob[i - 1] < threshold) || (x < w - 1 && prob[i + 1] < threshold) ||
        (y > 0 && prob[i - w] < threshold) || (y < h - 1 && prob[i + w] < threshold);
      if (edge) out.set([255, 255, 255, 255], i * 4);
    }
  }
  return out;
}
