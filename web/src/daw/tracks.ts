// Compute per-track metrics from a Bundle.  Each metric returns a (L × T) grid
// of floats; rendering normalizes per-track and applies a colormap.

import type { Bundle } from "../bundle";

export interface TrackGrid {
  values: Float32Array; // length L * T, row-major: index = layer * T + pos
  L: number;
  T: number;
  min: number;
  max: number;
}

function gridStats(values: Float32Array): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!isFinite(min)) min = 0;
  if (!isFinite(max)) max = 1;
  return { min, max };
}

/** Top-1 logit-lens probability at each (layer, position). 0..1. */
export function logitLensConfidenceGrid(bundle: Bundle): TrackGrid {
  const L = bundle.nLayers;
  const T = bundle.nTokens;
  const values = new Float32Array(L * T);
  if (!bundle.hasLogitLens()) return { values, L, T, min: 0, max: 1 };
  for (let layer = 0; layer < L; layer++) {
    for (let pos = 0; pos < T; pos++) {
      const { probs } = bundle.logitLensTop(layer, pos);
      values[layer * T + pos] = probs[0];
    }
  }
  return { values, L, T, ...gridStats(values) };
}

/** Mean attention entropy across heads at each (layer, position).
 * High entropy = diffuse attention; low = sharp focus. */
export function attentionEntropyGrid(bundle: Bundle): TrackGrid {
  const L = bundle.nLayers;
  const T = bundle.nTokens;
  const H = bundle.nHeads;
  const values = new Float32Array(L * T);
  for (let layer = 0; layer < L; layer++) {
    const pattern = bundle.attentionPattern(layer); // (H, T, T)
    const data = pattern.data as Float32Array;
    for (let pos = 0; pos < T; pos++) {
      let acc = 0;
      for (let h = 0; h < H; h++) {
        // row = pattern[h, pos, :]
        const rowStart = (h * T + pos) * T;
        let h_entropy = 0;
        for (let j = 0; j < T; j++) {
          const p = data[rowStart + j];
          if (p > 0) h_entropy -= p * Math.log(p);
        }
        acc += h_entropy;
      }
      values[layer * T + pos] = acc / H;
    }
  }
  return { values, L, T, ...gridStats(values) };
}

/** L2 norm of the MLP-output contribution at each (layer, position). */
export function mlpMagnitudeGrid(bundle: Bundle): TrackGrid {
  const L = bundle.nLayers;
  const T = bundle.nTokens;
  const D = bundle.dModel;
  const values = new Float32Array(L * T);
  for (let layer = 0; layer < L; layer++) {
    const view = bundle.mlpOut(layer); // (T, d_model)
    const data = view.data as Float32Array;
    for (let pos = 0; pos < T; pos++) {
      let sum = 0;
      const base = pos * D;
      for (let d = 0; d < D; d++) {
        const v = data[base + d];
        sum += v * v;
      }
      values[layer * T + pos] = Math.sqrt(sum);
    }
  }
  return { values, L, T, ...gridStats(values) };
}

/** L2 norm of the residual stream at a chosen stage. */
export function residualMagnitudeGrid(bundle: Bundle, stage: "pre" | "mid" | "post"): TrackGrid {
  const L = bundle.nLayers;
  const T = bundle.nTokens;
  const D = bundle.dModel;
  const values = new Float32Array(L * T);
  for (let layer = 0; layer < L; layer++) {
    const view = bundle.resid(layer, stage);
    const data = view.data as Float32Array;
    for (let pos = 0; pos < T; pos++) {
      let sum = 0;
      const base = pos * D;
      for (let d = 0; d < D; d++) {
        const v = data[base + d];
        sum += v * v;
      }
      values[layer * T + pos] = Math.sqrt(sum);
    }
  }
  return { values, L, T, ...gridStats(values) };
}

// -- "Phoenix" colormap: deep-space → electric blue → red → hot-gold. --
// Designed to read as black/blue/red while keeping enough hue variation that
// subtle values are still distinguishable from background.
const COLORMAP_STOPS: [number, [number, number, number]][] = [
  [0.00, [3, 4, 12]],      // near-black, faint indigo
  [0.22, [14, 30, 92]],    // deep navy
  [0.46, [52, 96, 230]],   // electric blue
  [0.66, [170, 60, 180]],  // magenta hinge
  [0.84, [228, 56, 64]],   // vibrant red
  [1.00, [255, 210, 110]], // hot gold highlight
];

export function colormap(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  for (let i = 0; i < COLORMAP_STOPS.length - 1; i++) {
    const [t0, c0] = COLORMAP_STOPS[i];
    const [t1, c1] = COLORMAP_STOPS[i + 1];
    if (x <= t1) {
      const f = (x - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return COLORMAP_STOPS[COLORMAP_STOPS.length - 1][1];
}

export function rgb(c: [number, number, number]): string {
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}
